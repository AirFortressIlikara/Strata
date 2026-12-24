// lggpu/lggpu_nvme_store.hpp - 16 KiB-aligned NVMe expert tier store with LRU RAM cache.
// Mirrors Strata's .strata / q4lite slab alignment (O_DIRECT or buffered pread()).
#pragma once

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <list>
#include <unordered_map>
#include <vector>

namespace strata::lggpu {

struct NvmeStoreStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t bytes_read = 0;
    size_t cached_slots = 0;
    size_t max_slots = 0;
    bool direct_io = false;
};

class NvmeExpertStore {
  public:
    static constexpr size_t kAlign = 16384;  // Matches Strata's 16 KiB slab alignment.

    NvmeExpertStore() = default;
    ~NvmeExpertStore() { close(); }

    NvmeExpertStore(const NvmeExpertStore&) = delete;
    NvmeExpertStore& operator=(const NvmeExpertStore&) = delete;

    bool open(const char* path, size_t expert_bytes, size_t max_cache_slots, bool use_direct) {
        close();
        if (!path || expert_bytes == 0 || max_cache_slots == 0) return false;
        if ((expert_bytes % kAlign) != 0) return false;

        int flags = O_RDONLY;
#ifdef O_DIRECT
        if (use_direct) flags |= O_DIRECT;
#endif
        int fd = ::open(path, flags);
        if (fd < 0 && use_direct) {
            // Fall back to buffered pread if filesystem rejects O_DIRECT.
            use_direct = false;
            fd = ::open(path, O_RDONLY);
        }
        if (fd < 0) return false;

        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < (off_t) expert_bytes) {
            ::close(fd);
            return false;
        }

        fd_ = fd;
        expert_bytes_ = expert_bytes;
        aligned_bytes_ = expert_bytes;
        max_slots_ = max_cache_slots;
        direct_io_ = use_direct;
        num_experts_ = (size_t) st.st_size / expert_bytes;
        stats_ = NvmeStoreStats{};
        stats_.max_slots = max_slots_;
        stats_.direct_io = direct_io_;

        slots_.resize(max_slots_);
        for (size_t i = 0; i < max_slots_; ++i) {
            void* p = nullptr;
            if (::posix_memalign(&p, kAlign, aligned_bytes_) != 0 || !p) {
                close();
                return false;
            }
            slots_[i] = static_cast<uint8_t*>(p);
            free_slots_.push_back(i);
        }
        return true;
    }

    void close() {
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        for (uint8_t* p : slots_) std::free(p);
        slots_.clear();
        free_slots_.clear();
        lru_.clear();
        map_.clear();
        num_experts_ = 0;
        expert_bytes_ = 0;
        aligned_bytes_ = 0;
        max_slots_ = 0;
        direct_io_ = false;
    }

    void clear_cache() {
        lru_.clear();
        map_.clear();
        free_slots_.clear();
        for (size_t i = 0; i < slots_.size(); ++i) free_slots_.push_back(i);
        stats_.cached_slots = 0;
    }

    size_t num_experts() const noexcept { return num_experts_; }
    size_t expert_bytes() const noexcept { return expert_bytes_; }
    const NvmeStoreStats& stats() const noexcept { return stats_; }

    const uint8_t* get(uint32_t expert_id) {
        if (fd_ < 0 || expert_id >= num_experts_) return nullptr;

        auto it = map_.find(expert_id);
        if (it != map_.end()) {
            ++stats_.hits;
            lru_.splice(lru_.begin(), lru_, it->second.lru_it);
            return slots_[it->second.slot];
        }

        ++stats_.misses;
        size_t slot = 0;
        if (!free_slots_.empty()) {
            slot = free_slots_.back();
            free_slots_.pop_back();
        } else {
            const uint32_t victim = lru_.back();
            lru_.pop_back();
            auto vit = map_.find(victim);
            slot = vit->second.slot;
            map_.erase(vit);
        }

        uint8_t* dst = slots_[slot];
        const off_t off = (off_t) expert_id * (off_t) expert_bytes_;
        size_t done = 0;
        while (done < aligned_bytes_) {
            const ssize_t n = ::pread(fd_, dst + done, aligned_bytes_ - done, off + (off_t) done);
            if (n < 0) {
                if (errno == EINTR) continue;
                free_slots_.push_back(slot);
                return nullptr;
            }
            if (n == 0) {
                free_slots_.push_back(slot);
                return nullptr;
            }
            done += (size_t) n;
        }
        stats_.bytes_read += done;

        lru_.push_front(expert_id);
        map_[expert_id] = Entry{slot, lru_.begin()};
        stats_.cached_slots = map_.size();
        return dst;
    }

  private:
    struct Entry {
        size_t slot = 0;
        std::list<uint32_t>::iterator lru_it;
    };

    int fd_ = -1;
    size_t num_experts_ = 0;
    size_t expert_bytes_ = 0;
    size_t aligned_bytes_ = 0;
    size_t max_slots_ = 0;
    bool direct_io_ = false;
    NvmeStoreStats stats_{};

    std::vector<uint8_t*> slots_;
    std::vector<size_t> free_slots_;
    std::list<uint32_t> lru_;
    std::unordered_map<uint32_t, Entry> map_;
};

}  // namespace strata::lggpu
