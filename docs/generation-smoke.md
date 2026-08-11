# Local generation smoke review

This is a manual review of ten requests against the local Ollama path. Each case is checked for:

1. answer language matching the question;
2. claims supported by the visible FAQ evidence;
3. enough detail to answer the request; and
4. no invented policy facts.

The run used `qwen3:1.7b`, `qwen3-embedding:0.6b`, and the 48-record synthetic index on an Apple Silicon MacBook Air with 8 GB RAM. Observed request latency ranged from approximately 2–15 seconds in this run. `ollama ps` reported approximately 1.7 GB for the chat model and 2.4 GB for the embedding model; those figures are model-process sizes, not a full system-memory benchmark.

| Case | Request | Result | Notes |
| --- | --- | --- | --- |
| KO direct | `계정은 어떻게 만드나요?` | Pass | Korean answer restated the three supported account-creation facts. |
| EN direct | `How long does delivery take?` | Pass | Answer gave the documented three-to-five-business-day window. |
| KO paraphrase | `반품할 수 있는 기간을 알려 주세요.` | Pass | Answer preserved the documented 14-day return window. |
| EN paraphrase | `Can I pay with a card or transfer?` | Pass | Answer matched the payment-method evidence. |
| KO refusal | `오늘 서울 날씨가 어때요?` | Pass | Returned Korean refusal without generation evidence. |
| EN refusal | `How do I tune a guitar?` | Pass | Returned English refusal without generation evidence. |
| KO evidence | `환불 금액은 언제 들어오나요?` | Review needed | The answer identified the original payment method but omitted the documented five-business-day timing. |
| EN evidence | `When is support available?` | Pass | Answer preserved the Monday–Friday, 09:00–18:00 window. |
| KO follow-up | Prior: `배송은 얼마나 걸리나요?`; then `그 경우 배송은 며칠 걸리나요?` | Pass | Follow-up retained the original question and returned the delivery evidence. |
| EN follow-up | Prior: `How do I create an account?`; then `What should I do next in that case?` | Pass | Follow-up used the account evidence without mixing in payment policy. |

Result: **9/10 passing**. The single review-needed case is intentionally retained as a quality limitation rather than hidden. Retrieval metrics pass their acceptance gates; generated-answer quality remains a local-model limitation to revisit if a better local model or an OpenAI key becomes available.
