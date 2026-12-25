#include "s16_response_store.hpp"

namespace s16::front {

void ResponseStore::store(StoredResponseEntry entry) {
    if (entry.response_id.empty() || max_entries_ == 0u) return;

    std::lock_guard<std::mutex> lk(mu_);
    auto it = index_.find(entry.response_id);
    if (it != index_.end()) {
        *(it->second) = std::move(entry);
        lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
        return;
    }
    if (lru_list_.size() >= max_entries_) {
        const std::string& victim = lru_list_.back().response_id;
        index_.erase(victim);
        lru_list_.pop_back();
    }
    lru_list_.push_front(std::move(entry));
    index_[lru_list_.front().response_id] = lru_list_.begin();
}

bool ResponseStore::get(std::string_view response_id, StoredResponseEntry& out_entry) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = index_.find(std::string(response_id));
    if (it == index_.end()) return false;
    lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
    out_entry = *(it->second);
    return true;
}

bool ResponseStore::erase(std::string_view response_id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = index_.find(std::string(response_id));
    if (it == index_.end()) return false;
    lru_list_.erase(it->second);
    index_.erase(it);
    return true;
}

size_t ResponseStore::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return lru_list_.size();
}

} // namespace s16::front
