"""Numba-compiled and NumPy-vectorized kernels for on-chip memory simulation.

Used by CoreOnmem, ProfilePolicy, and SpmPolicy to accelerate cache, profile,
and SPM policies. Falls back to the pure-Python implementations in
onmem_policies.py and cache_modules/ when numba is unavailable or
EONSIM_ONCHIP_FAST=0 is set.
"""

import os

import numpy as np

try:
    from numba import njit
    _NUMBA_OK = True
except Exception:
    _NUMBA_OK = False

    def njit(*args, **kwargs):
        def wrap(f):
            return f
        return wrap


def is_enabled():
    if os.getenv("EONSIM_ONCHIP_FAST", "1").strip() == "0":
        return False
    return _NUMBA_OK


def disabled_reason():
    if os.getenv("EONSIM_ONCHIP_FAST", "1").strip() == "0":
        return "EONSIM_ONCHIP_FAST=0"
    if not _NUMBA_OK:
        return "numba not installed"
    return None


def batch_tags_sets(addrs, cache_index_bits, cache_offset_bits, cache_set):
    """Compute cache tags and set indices for an array of addresses."""
    a = np.asarray(addrs, dtype=np.int64)
    tag_mask_bits = (1 << (cache_index_bits + cache_offset_bits)) - 1
    tags = a & np.int64(~tag_mask_bits)
    if cache_index_bits == 0:
        sets = np.zeros(a.shape, dtype=np.int64)
    else:
        mask = ((1 << cache_index_bits) - 1) << cache_offset_bits
        sets = ((a & np.int64(mask)) >> np.int64(cache_offset_bits)) % np.int64(cache_set)
    return tags, sets


def member_of_sorted(sorted_values, a):
    """Return boolean mask of elements in sorted_values (ascending int64)."""
    a = np.asarray(a, dtype=np.int64)
    sv = np.asarray(sorted_values, dtype=np.int64)
    if sv.shape[0] == 0 or a.shape[0] == 0:
        return np.zeros(a.shape[0], dtype=np.bool_)
    pos = np.searchsorted(sv, a)
    pos[pos >= sv.shape[0]] = sv.shape[0] - 1
    return sv[pos] == a


def round_robin_order(lengths):
    """Return permutation interleaving core access streams one access per turn."""
    lengths = [int(x) for x in lengths]
    n = len(lengths)
    keys = [np.arange(L, dtype=np.int64) * n + c for c, L in enumerate(lengths)]
    if not keys:
        return np.zeros(0, dtype=np.int64)
    return np.argsort(np.concatenate(keys), kind="stable")


@njit(cache=True)
def _srrip_run(tags, sets, st_tags, st_rrpv, st_count, max_rrpv, insert_rrpv, hits):
    n = tags.shape[0]
    ways = st_tags.shape[1]
    for i in range(n):
        t = tags[i]
        s = sets[i]
        cnt = st_count[s]
        hit_way = -1
        for w in range(cnt):
            if st_tags[s, w] == t:
                hit_way = w
                break
        if hit_way >= 0:
            st_rrpv[s, hit_way] = 0
            hits[i] = 1
            continue
        hits[i] = 0
        if cnt < ways:
            st_tags[s, cnt] = t
            st_rrpv[s, cnt] = insert_rrpv
            st_count[s] = cnt + 1
            continue
        # Advance all ways uniformly if none has reached max_rrpv yet.
        top = st_rrpv[s, 0]
        for w in range(1, ways):
            if st_rrpv[s, w] > top:
                top = st_rrpv[s, w]
        if top < max_rrpv:
            add = max_rrpv - top
            for w in range(ways):
                st_rrpv[s, w] += add
        victim = 0
        for w in range(ways):
            if st_rrpv[s, w] >= max_rrpv:
                victim = w
                break
        st_tags[s, victim] = t
        st_rrpv[s, victim] = insert_rrpv


class SRRIPArrayState:
    """Array-backed SRRIP cache state for compiled batch execution."""

    def __init__(self, cache_config):
        self.cache_way = int(cache_config["way"])
        self.cache_set = int(cache_config["set_count"])
        rrpv_bits = int(cache_config["rrpv_bits"])
        self.max_rrpv = (1 << rrpv_bits) - 1
        self.insert_rrpv = int(cache_config["rrpv_insert"])

    def initialize(self):
        self.st_tags = np.zeros((self.cache_set, self.cache_way), dtype=np.int64)
        self.st_rrpv = np.zeros((self.cache_set, self.cache_way), dtype=np.int64)
        self.st_count = np.zeros(self.cache_set, dtype=np.int64)
        self.on_mem = self.st_tags

    def run(self, tags, sets):
        tags = np.ascontiguousarray(tags, dtype=np.int64)
        sets = np.ascontiguousarray(sets, dtype=np.int64)
        hits = np.zeros(tags.shape[0], dtype=np.uint8)
        _srrip_run(
            tags,
            sets,
            self.st_tags,
            self.st_rrpv,
            self.st_count,
            np.int64(self.max_rrpv),
            np.int64(self.insert_rrpv),
            hits,
        )
        return hits.view(np.bool_)


def next_use_positions(lines):
    """Compute next occurrence index for each element, or len(lines) + 1 if none."""
    lines = np.asarray(lines, dtype=np.int64)
    n = lines.shape[0]
    nxt = np.full(n, n + 1, dtype=np.int64)
    if n < 2:
        return nxt
    order = np.argsort(lines, kind="stable")
    sorted_lines = lines[order]
    same = sorted_lines[1:] == sorted_lines[:-1]
    nxt[order[:-1][same]] = order[1:][same]
    return nxt


@njit(cache=True)
def _opt_run(tags, sets, next_access, cursor, st_tags, st_next, st_count, hits):
    n = tags.shape[0]
    ways = st_tags.shape[1]
    for i in range(n):
        cur = next_access[cursor]
        cursor += 1
        t = tags[i]
        s = sets[i]
        cnt = st_count[s]
        hit_way = -1
        for w in range(cnt):
            if st_tags[s, w] == t:
                hit_way = w
                break
        if hit_way >= 0:
            st_next[s, hit_way] = cur
            hits[i] = 1
            continue
        hits[i] = 0
        if cnt < ways:
            st_tags[s, cnt] = t
            st_next[s, cnt] = cur
            st_count[s] = cnt + 1
            continue
        victim = 0
        far = st_next[s, 0]
        for w in range(1, ways):
            if st_next[s, w] > far:
                far = st_next[s, w]
                victim = w
        st_tags[s, victim] = t
        st_next[s, victim] = cur
    return cursor


class OptArrayState:
    """Array-backed Belady OPT cache state for compiled batch execution."""

    def __init__(self, cache_config):
        self.cache_way = int(cache_config["way"])
        self.cache_set = int(cache_config["set_count"])
        self.cache_line_size = int(cache_config["line_size"])
        self.next_access = np.zeros(0, dtype=np.int64)

    def prepare(self, flat_addrs):
        print("Preprocessing OPT trace (Flattening & Line Identification)...")
        cache_offset_bits = int(np.log2(self.cache_line_size - 1) + 1)
        offset_mask_bits = (1 << cache_offset_bits) - 1
        flat_lines = np.asarray(flat_addrs, dtype=np.int64) & np.int64(~offset_mask_bits)
        print("Preprocessing OPT trace (Calculating Next Use)...")
        self.next_access = next_use_positions(flat_lines)
        print("OPT Preprocessing Done.")

    def initialize(self):
        self.st_tags = np.zeros((self.cache_set, self.cache_way), dtype=np.int64)
        self.st_next = np.full((self.cache_set, self.cache_way), -1, dtype=np.int64)
        self.st_count = np.zeros(self.cache_set, dtype=np.int64)
        self.cursor = 0
        self.on_mem = self.st_tags

    def run(self, tags, sets):
        tags = np.ascontiguousarray(tags, dtype=np.int64)
        sets = np.ascontiguousarray(sets, dtype=np.int64)
        hits = np.zeros(tags.shape[0], dtype=np.uint8)
        if self.cursor + tags.shape[0] > self.next_access.shape[0]:
            raise RuntimeError("OPT trace exhausted: received more accesses than prepared")
        self.cursor = int(
            _opt_run(
                tags,
                sets,
                self.next_access,
                np.int64(self.cursor),
                self.st_tags,
                self.st_next,
                self.st_count,
                hits,
            )
        )
        return hits.view(np.bool_)


@njit(cache=True)
def _lru_run(tags, sets, st_tags, st_stamp, st_count, clock, hits):
    n = tags.shape[0]
    ways = st_tags.shape[1]
    for i in range(n):
        t = tags[i]
        s = sets[i]
        cnt = st_count[s]
        hit_way = -1
        for w in range(cnt):
            if st_tags[s, w] == t:
                hit_way = w
                break
        clock += 1
        if hit_way >= 0:
            st_stamp[s, hit_way] = clock
            hits[i] = 1
            continue
        hits[i] = 0
        if cnt < ways:
            st_tags[s, cnt] = t
            st_stamp[s, cnt] = clock
            st_count[s] = cnt + 1
            continue
        victim = 0
        old = st_stamp[s, 0]
        for w in range(1, ways):
            if st_stamp[s, w] < old:
                old = st_stamp[s, w]
                victim = w
        st_tags[s, victim] = t
        st_stamp[s, victim] = clock
    return clock


class LRUArrayState:
    """Array-backed LRU cache state for compiled batch execution."""

    def __init__(self, cache_config):
        self.cache_way = int(cache_config["way"])
        self.cache_set = int(cache_config["set_count"])

    def initialize(self):
        self.st_tags = np.zeros((self.cache_set, self.cache_way), dtype=np.int64)
        self.st_stamp = np.zeros((self.cache_set, self.cache_way), dtype=np.int64)
        self.st_count = np.zeros(self.cache_set, dtype=np.int64)
        self.clock = 0
        self.on_mem = self.st_tags

    def run(self, tags, sets):
        tags = np.ascontiguousarray(tags, dtype=np.int64)
        sets = np.ascontiguousarray(sets, dtype=np.int64)
        hits = np.zeros(tags.shape[0], dtype=np.uint8)
        self.clock = int(
            _lru_run(
                tags,
                sets,
                self.st_tags,
                self.st_stamp,
                self.st_count,
                np.int64(self.clock),
                hits,
            )
        )
        return hits.view(np.bool_)


@njit(cache=True)
def _lfu_run(tags, sets, st_tags, st_freq, st_stamp, st_count, max_counter, clock, hits):
    n = tags.shape[0]
    ways = st_tags.shape[1]
    for i in range(n):
        t = tags[i]
        s = sets[i]
        cnt = st_count[s]
        hit_way = -1
        for w in range(cnt):
            if st_tags[s, w] == t:
                hit_way = w
                break
        clock += 1
        if hit_way >= 0:
            f = st_freq[s, hit_way] + 1
            if f > max_counter:
                f = max_counter
            st_freq[s, hit_way] = f
            st_stamp[s, hit_way] = clock
            hits[i] = 1
            continue
        hits[i] = 0
        if cnt < ways:
            st_tags[s, cnt] = t
            st_freq[s, cnt] = 1
            st_stamp[s, cnt] = clock
            st_count[s] = cnt + 1
            continue
        victim = 0
        bf = st_freq[s, 0]
        bs = st_stamp[s, 0]
        for w in range(1, ways):
            fw = st_freq[s, w]
            if fw < bf or (fw == bf and st_stamp[s, w] < bs):
                bf = fw
                bs = st_stamp[s, w]
                victim = w
        st_tags[s, victim] = t
        st_freq[s, victim] = 1
        st_stamp[s, victim] = clock
    return clock


class LFUArrayState:
    """Array-backed LFU cache state (no aging only)."""

    def __init__(self, cache_config):
        self.cache_way = int(cache_config["way"])
        self.cache_set = int(cache_config["set_count"])
        counter_bits = int(cache_config.get("lfu_counter_bits", 8))
        self.max_counter = (1 << counter_bits) - 1
        if int(cache_config.get("lfu_aging_interval", 0)) != 0:
            raise ValueError("LFUArrayState supports lfu_aging_interval = 0 only")

    def initialize(self):
        self.st_tags = np.zeros((self.cache_set, self.cache_way), dtype=np.int64)
        self.st_freq = np.zeros((self.cache_set, self.cache_way), dtype=np.int64)
        self.st_stamp = np.zeros((self.cache_set, self.cache_way), dtype=np.int64)
        self.st_count = np.zeros(self.cache_set, dtype=np.int64)
        self.clock = 0
        self.on_mem = self.st_tags

    def run(self, tags, sets):
        tags = np.ascontiguousarray(tags, dtype=np.int64)
        sets = np.ascontiguousarray(sets, dtype=np.int64)
        hits = np.zeros(tags.shape[0], dtype=np.uint8)
        self.clock = int(
            _lfu_run(
                tags,
                sets,
                self.st_tags,
                self.st_freq,
                self.st_stamp,
                self.st_count,
                np.int64(self.max_counter),
                np.int64(self.clock),
                hits,
            )
        )
        return hits.view(np.bool_)


@njit(cache=True)
def profile_srrip_logger_run(addrs, sets, st_tags, st_rrpv, st_count, max_rrpv, insert_rrpv, hits):
    """Per-set SRRIP logger for profile_dynamic_SRRIP."""
    n = addrs.shape[0]
    ways = st_tags.shape[1]
    for i in range(n):
        a = addrs[i]
        s = sets[i]
        cnt = st_count[s]
        hit_way = -1
        for w in range(cnt):
            if st_tags[s, w] == a:
                hit_way = w
                break
        if hit_way >= 0:
            st_rrpv[s, hit_way] = 0
            hits[i] = 1
            continue
        hits[i] = 0
        if cnt < ways:
            st_tags[s, cnt] = a
            st_rrpv[s, cnt] = insert_rrpv
            st_count[s] = cnt + 1
            continue
        while True:
            victim = -1
            for w in range(ways):
                if st_rrpv[s, w] == max_rrpv:
                    victim = w
                    break
            if victim >= 0:
                st_tags[s, victim] = a
                st_rrpv[s, victim] = insert_rrpv
                break
            for w in range(ways):
                v = st_rrpv[s, w] + 1
                st_rrpv[s, w] = v if v < max_rrpv else max_rrpv
