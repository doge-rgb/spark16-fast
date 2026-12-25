#ifndef S16_FRONT_RESPONSE_STORE_HPP_
#define S16_FRONT_RESPONSE_STORE_HPP_

#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "s16_json.hpp"
#include "s16_xtml.hpp"

namespace s16::front {

/* ============================================================================
 * ResponseStore: Bounded In-RAM LRU Store for OpenAI `/v1/responses`
 *
 * Chains `previous_response_id` turns through the exact same `ChatMessage`
 * sequence (including full assistant `reasoning_content` & `tool_calls`),
 * guaranteeing 100% `HybridRadixPrefixCache` token-prefix reuse without pinning
 * active engine slots between turns.
 * ============================================================================ */

struct StoredResponseEntry {
    std::string              response_id{};
    uint64_t                 created_at = 0ULL;
    std::string              model{};
    std::vector<ChatMessage> conversation_history{};
    JsonValue                response_json{};
};

class ResponseStore {
public:
    explicit ResponseStore(size_t max_entries = 4096u) noexcept
        : max_entries_(max_entries) {}

    void store(StoredResponseEntry entry);
    bool get(std::string_view response_id, StoredResponseEntry& out_entry);
    bool erase(std::string_view response_id);
    size_t size() const;

private:
    size_t max_entries_;
    mutable std::mutex mu_;
    using ListType = std::list<StoredResponseEntry>;
    ListType lru_list_;
    std::unordered_map<std::string, ListType::iterator> index_;
};

} // namespace s16::front

#endif /* S16_FRONT_RESPONSE_STORE_HPP_ */
