from collections import OrderedDict
from cache_modules.lru_module import LRUModule


class LFUModule:
    """Set-local LFU state with LRU tie-breaking."""

    def __init__(self, cache_way, counter_bits=8, aging_interval=0):
        self.cache_way = cache_way
        self.counter_bits = counter_bits
        self.aging_interval = aging_interval
        self.max_counter = (1 << counter_bits) - 1

        self.freq = {}
        self.access_counter = 0

        # Use O(1) frequency buckets (LRU -> MRU per bucket) when aging is disabled.
        self._use_o1 = (self.aging_interval == 0)
        if self._use_o1:
            self.recency = None
            self.freq_buckets = {}
            self.min_freq = 0
        else:
            self.recency = LRUModule(cache_way)
            self.freq_buckets = None
            self.min_freq = 0

    def _apply_aging(self):
        for tag in list(self.freq.keys()):
            self.freq[tag] >>= 1

    def _tick(self):
        self.access_counter += 1
        if self.aging_interval > 0 and self.access_counter % self.aging_interval == 0:
            self._apply_aging()

    def _access_no_aging_o1(self, tag):
        self.access_counter += 1

        if tag in self.freq:
            old_freq = self.freq[tag]
            new_freq = min(self.max_counter, old_freq + 1)
            if new_freq == old_freq:
                self.freq_buckets[old_freq].move_to_end(tag)
                return True, None

            old_bucket = self.freq_buckets[old_freq]
            del old_bucket[tag]
            if not old_bucket:
                del self.freq_buckets[old_freq]
                if old_freq == self.min_freq:
                    self.min_freq = new_freq

            new_bucket = self.freq_buckets.get(new_freq)
            if new_bucket is None:
                new_bucket = OrderedDict()
                self.freq_buckets[new_freq] = new_bucket
            new_bucket[tag] = None
            self.freq[tag] = new_freq
            return True, None

        victim = None
        if len(self.freq) >= self.cache_way:
            min_bucket = self.freq_buckets[self.min_freq]
            victim, _ = min_bucket.popitem(last=False)
            if not min_bucket:
                del self.freq_buckets[self.min_freq]
            del self.freq[victim]

        self.freq[tag] = 1
        bucket = self.freq_buckets.get(1)
        if bucket is None:
            bucket = OrderedDict()
            self.freq_buckets[1] = bucket
        bucket[tag] = None
        self.min_freq = 1
        return False, victim

    def access(self, tag):
        """Access a tag and update LFU/LRU state. Returns (hit, victim)."""
        if self._use_o1:
            return self._access_no_aging_o1(tag)

        self._tick()

        if tag in self.freq:
            self.freq[tag] = min(self.max_counter, self.freq[tag] + 1)
            self.recency.search_and_access(tag)
            return True, None

        victim = None
        if len(self.freq) >= self.cache_way:
            min_freq = min(self.freq.values())
            candidates = {line for line, value in self.freq.items() if value == min_freq}
            victim = self.recency.find_lru_in_candidates(candidates)
            if victim is None:
                victim = next(iter(candidates))

            self.recency.remove_addr(victim)
            del self.freq[victim]

        self.freq[tag] = 1
        self.recency.insert_node(tag)
        return False, victim
