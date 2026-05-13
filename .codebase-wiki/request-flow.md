# How LLM Requests Flow Through LiteLLM

This document explains the full lifecycle of an LLM request — from your code to the provider and back. Written for newcomers with ASCII diagrams.

---

## The Short Version

```
  You call:  litellm.acompletion(model="gpt-4", messages=[...])
       |
       v
  LiteLLM figures out which provider to use (OpenAI? Azure? Anthropic?)
       |
       v
  If you have a Router: pick the best deployment (load balancing)
       |
       v
  Call the actual LLM provider
       |
       v
  Return the response to you
```

That's the happy path. The rest of this doc covers everything that can happen along the way.

---

## Path 1: Direct Call (No Router)

The simplest path. You call `litellm.completion()` or `litellm.acompletion()` directly.

```
  Your code:
  response = await litellm.acompletion(model="gpt-4", messages=[...])
       |
       v
  +------------------------------------------------------+
  |  @client DECORATOR (litellm/utils.py)                |
  |                                                      |
  |  This wrapper runs before EVERY litellm call:        |
  |   1. Set up logging                                  |
  |   2. Load credentials (API keys, etc.)               |
  |   3. Check cache — is this request cached?           |
  |   4. Check budget — are we over the spending limit?  |
  |   5. Run the actual LLM call                         |
  |   6. Fire callbacks (logging, observability)         |
  +------------------------------------------------------+
       |
       v
  +------------------------------------------------------+
  |  litellm.acompletion() (litellm/main.py)             |
  |                                                      |
  |  1. Validate your input (messages, tools, etc.)      |
  |  2. Figure out the provider:                         |
  |     "gpt-4"  -> OpenAI                               |
  |     "claude-3-opus" -> Anthropic                     |
  |     "azure/gpt-4" -> Azure OpenAI                   |
  |  3. Convert params to provider-specific format       |
  |  4. Create a Logging object                          |
  |  5. Dispatch to the right provider handler           |
  +------------------------------------------------------+
       |
       v
  +------------------------------------------------------+
  |  PROVIDER HANDLER                                    |
  |  (e.g., openai_chat_completions.completion())        |
  |                                                      |
  |  Makes the actual HTTP call to the LLM API           |
  |  Handles sync/async, streaming, retries              |
  +------------------------------------------------------+
       |
       v
  Response back to you
```

**When to use this:** Simple setups, single provider, no need for load balancing or fallbacks.

---

## Path 2: Router Call (Multiple Deployments)

When you have multiple deployments of the same model (e.g., 3 Azure endpoints for GPT-4), you use the Router.

```python
from litellm import Router

router = Router(model_list=[
    {"model_name": "gpt-4", "litellm_params": {"model": "azure/gpt-4-deployment-1", ...}},
    {"model_name": "gpt-4", "litellm_params": {"model": "azure/gpt-4-deployment-2", ...}},
    {"model_name": "gpt-4", "litellm_params": {"model": "openai/gpt-4", ...}},
])

response = await router.acompletion(model="gpt-4", messages=[...])
```

Here's what happens:

```
  router.acompletion(model="gpt-4", messages=[...])
       |
       v
  +------------------------------------------------------+
  |  1. FALLBACK WRAPPER                                 |
  |     "If this fails, try other models"                |
  +------------------------------------------------------+
       |
       v
  +------------------------------------------------------+
  |  2. RETRY WRAPPER                                    |
  |     "If this fails with a retryable error, try again"|
  +------------------------------------------------------+
       |
       v
  +------------------------------------------------------+
  |  3. PICK A DEPLOYMENT (this is the key part)         |
  |                                                      |
  |     "gpt-4" maps to 3 deployments. Which one?        |
  |                                                      |
  |     Step A: Get all "gpt-4" deployments              |
  |     Step B: Remove unhealthy ones                    |
  |     Step C: Remove ones in cooldown                  |
  |     Step D: Remove ones that can't handle the request|
  |              (context window too small, etc.)        |
  |     Step E: Apply load balancing strategy            |
  |                                                      |
  |     Result: deployment-2 is the winner               |
  +------------------------------------------------------+
       |
       v
  +------------------------------------------------------+
  |  4. CALL litellm.acompletion()                       |
  |     with deployment-2's specific params              |
  |     (model="azure/gpt-4-deployment-2", api_key=...)  |
  +------------------------------------------------------+
       |
       v
  +------------------------------------------------------+
  |  5. UPDATE METRICS                                   |
  |     - Record latency                                 |
  |     - Update token usage counters                    |
  |     - Track success/failure                          |
  +------------------------------------------------------+
       |
       v
  Response back to you
```

---

## How the Router Picks a Deployment

This is the heart of LiteLLM's routing. Here's the detailed flow:

```
  "I need a deployment for model 'gpt-4'"
       |
       v
  +------------------------------------------+
  | Step 1: Find all "gpt-4" deployments     |
  |   deployment-1: azure/gpt-4-east         |
  |   deployment-2: azure/gpt-4-west         |
  |   deployment-3: openai/gpt-4             |
  +------------------------------------------+
       |
       v
  +------------------------------------------+
  | Step 2: Remove unhealthy deployments     |
  |   Background health checks mark failed   |
  |   deployments as unhealthy               |
  |                                          |
  |   deployment-2: UNHEALTHY (removed)      |
  +------------------------------------------+
       |
       v
  +------------------------------------------+
  | Step 3: Remove cooled-down deployments   |
  |   Failed recently? In timeout? Skip it.  |
  |   (More on cooldown below)               |
  |                                          |
  |   All remaining: healthy                 |
  +------------------------------------------+
       |
       v
  +------------------------------------------+
  | Step 4: Pre-call checks                  |
  |   - Is the input too big for this model? |
  |   - Is the RPM limit already hit?        |
  |   - Does this key have access?           |
  +------------------------------------------+
       |
       v
  +------------------------------------------+
  | Step 5: Apply load balancing strategy    |
  |                                          |
  |   Strategies:                            |
  |   +---------------------------+----------+
  |   | simple-shuffle            | random pick (default)
  |   | latency-based             | pick fastest
  |   | usage-based               | pick least loaded
  |   | cost-based                | pick cheapest
  |   | least-busy                | pick fewest in-flight
  |   +---------------------------+----------+
  |                                          |
  |   Winner: deployment-1                   |
  +------------------------------------------+
```

### Load Balancing Strategies Explained

**simple-shuffle** (default)
Picks a deployment at random. If deployments have weights (e.g., `weight: 3`), it's weighted random. Simple and effective for most cases.

**latency-based**
Tracks how fast each deployment responds. Always picks the fastest one. Good when you have deployments in different regions and want to minimize response time.

**usage-based**
Tracks tokens-per-minute (TPM) per deployment. Picks the one with the lowest usage. Good for spreading cost evenly.

**cost-based**
Tracks how much each deployment has cost so far. Picks the cheapest one. Good when you have a mix of expensive and cheap models.

**least-busy**
Counts how many requests are currently in-flight per deployment. Picks the one with the fewest concurrent requests. Good for preventing overload.

---

## What Happens When Things Fail

### Retry Logic

```
  Request fails with an error
       |
       v
  +------------------------------------------+
  | Should I retry?                          |
  |                                          |
  | Retryable errors:                        |
  |   - Rate limit (429)                     |
  |   - Server error (500, 502, 503)         |
  |   - Timeout                              |
  |                                          |
  | NOT retryable:                           |
  |   - Bad request (400)                    |
  |   - Auth error (401, 403)                |
  |   - Not found (404)                      |
  +------------------------------------------+
       |
       | yes, retry
       v
  +------------------------------------------+
  | Is there another healthy deployment?     |
  |                                          |
  | YES: retry instantly (no wait)           |
  | NO:  wait with exponential backoff       |
  +------------------------------------------+
       |
       v
  Try again (up to num_retries times)
```

### Fallback Logic

When all retries for the current model are exhausted, try a different model:

```
  All retries for "gpt-4" failed
       |
       v
  +------------------------------------------+
  | Check fallbacks config:                  |
  |                                          |
  | fallbacks = [                            |
  |   {"gpt-4": ["claude-3", "gpt-3.5"]}    |
  | ]                                        |
  +------------------------------------------+
       |
       v
  +------------------------------------------+
  | Try "claude-3"                           |
  |   - Pick a deployment for claude-3       |
  |   - Retry with the same logic            |
  |   - If that fails too, try "gpt-3.5"     |
  +------------------------------------------+
       |
       v
  If all fallbacks fail: raise the error
```

There are also specialized fallbacks:
- **Context window fallbacks** — when input is too long for the model (e.g., fall back from GPT-4 to GPT-4-32k)
- **Content policy fallbacks** — when the content is rejected (e.g., fall back to a less restrictive model)

### Cooldown: Temporarily Removing Bad Deployments

When a deployment fails, LiteLLM doesn't just retry — it marks that deployment as "in cooldown" so future requests skip it for a while.

```
  deployment-1 returns 429 (rate limited)
       |
       v
  +------------------------------------------+
  | Should this deployment be cooled down?   |
  |                                          |
  | YES if:                                  |
  |   - 429 rate limit (immediate)           |
  |   - 100% failure rate with enough traffic|
  |   - >50% failure rate                    |
  |   - Non-retryable error (401, 500, etc.) |
  +------------------------------------------+
       |
       | yes
       v
  +------------------------------------------+
  | Add to cooldown cache                    |
  | Duration: default cooldown time          |
  | Key: "deployment:deployment-1:cooldown"  |
  +------------------------------------------+
       |
       v
  Future requests skip deployment-1
  until cooldown expires
```

This prevents the Router from repeatedly hitting a broken endpoint.

---

## Path 3: Proxy Server

The LiteLLM proxy is an HTTP server that wraps the Router with auth, rate limiting, and more.

```
  Client sends HTTP request:
  POST /v1/chat/completions
  Authorization: Bearer sk-your-key
  {"model": "gpt-4", "messages": [...]}
       |
       v
  +------------------------------------------------------+
  |  1. AUTHENTICATION (user_api_key_auth.py)            |
  |                                                      |
  |     Extract API key from header                      |
  |     Look up key in database                          |
  |     Check:                                           |
  |       - Is this key valid?                           |
  |       - Is it expired?                               |
  |       - Is the team over budget?                     |
  |       - Is the user over budget?                     |
  |       - Can this key access this model?              |
  |       - Is this key rate-limited?                    |
  |                                                      |
  |     If anything fails: 401/403/429 error             |
  +------------------------------------------------------+
       |
       | authenticated
       v
  +------------------------------------------------------+
  |  2. REQUEST PROCESSING (common_request_processing.py)|
  |                                                      |
  |     - Read request body                              |
  |     - Apply user overrides (default model, temp...)  |
  |     - Inject metadata (user_id, team_id, key_id)    |
  |     - Run pre-call hooks (guardrails, moderation)    |
  |     - Create Logging object                          |
  +------------------------------------------------------+
       |
       v
  +------------------------------------------------------+
  |  3. ROUTE TO LLM (route_llm_request.py)              |
  |                                                      |
  |     If router exists: router.acompletion(**data)     |
  |     Else: litellm.acompletion(**data)                |
  |                                                      |
  |     (This is where the Router flow from above kicks  |
  |      in — deployment selection, retries, fallbacks)  |
  +------------------------------------------------------+
       |
       v
  +------------------------------------------------------+
  |  4. RESPONSE                                         |
  |                                                      |
  |     If streaming:                                    |
  |       Return StreamingResponse (SSE chunks)          |
  |     If non-streaming:                                |
  |       Return JSON response                           |
  |                                                      |
  |     Add custom headers:                              |
  |       x-litellm-model: azure/gpt-4-deployment-1     |
  |       x-litellm-call-id: abc-123                     |
  |       x-litellm-cache-hit: false                     |
  +------------------------------------------------------+
```

### Rate Limiting in the Proxy

The proxy checks multiple rate limits before each request:

```
  Rate limit check (per request):
       |
       +---> Key limit:    max 100 RPM for this API key
       +---> User limit:   max 50 RPM for this user
       +---> Team limit:   max 500 RPM for this team
       +---> Model limit:  max 1000 RPM for this model
       |
       v
  Any limit exceeded? -> 429 Too Many Requests
```

Rate limits can be set on:
- Requests per minute (RPM)
- Tokens per minute (TPM)
- Max parallel requests

---

## Streaming: A Special Case

Streaming (`stream=True`) adds complexity because the response comes in chunks, not all at once.

### How Streaming Works

```
  Normal (non-streaming):
  You: "Tell me a joke"
  LLM: [waits... returns full response]
  You: get complete answer

  Streaming:
  You: "Tell me a joke"
  LLM: [chunk1] [chunk2] [chunk3] [done]
  You: see answer appear word by word
```

### CustomStreamWrapper

LiteLLM wraps every provider's streaming response in a `CustomStreamWrapper`. This normalizes the different chunk formats from OpenAI, Anthropic, Azure, etc. into one consistent format.

```
  Provider sends chunks (each format is different):
       |
       v
  +------------------------------------------+
  | CustomStreamWrapper                      |
  |                                          |
  | - Converts provider chunks to standard   |
  |   ModelResponseStream format             |
  | - Tracks tool calls across chunks        |
  | - Handles thinking/reasoning blocks      |
  | - Detects when stream is done            |
  +------------------------------------------+
       |
       v
  You get consistent chunks regardless of provider
```

### Mid-Stream Fallback

What if the LLM fails *while* streaming? LiteLLM can switch to a fallback model mid-stream:

```
  Streaming from GPT-4...
  [chunk1] [chunk2] [chunk3] ERROR!
       |
       v
  +------------------------------------------+
  | LiteLLM catches the error                |
  | Builds a "continuation" prompt:          |
  |   "Here's what you said so far:          |
  |    [chunk1][chunk2][chunk3]              |
  |    Please continue from where you left   |
  |    off."                                 |
  +------------------------------------------+
       |
       v
  +------------------------------------------+
  | Sends continuation to fallback model     |
  | (e.g., Claude-3)                         |
  |                                          |
  | You see:                                 |
  |   [chunk1] [chunk2] [chunk3] [claude1]   |
  |   [claude2] [claude3] [done]             |
  +------------------------------------------+
```

The transition is seamless — the client just sees chunks keep coming.

---

## Callbacks: Observability Hooks

At various points in the request lifecycle, LiteLLM fires callbacks. These let you log, monitor, and track every request.

```
  Request lifecycle with callbacks:
       |
       v
  +--- INPUT CALLBACKS (before LLM call) ---+
  |  - Log the request                       |
  |  - Track pre-call metrics                |
  +------------------------------------------+
       |
       v
  [LLM call happens]
       |
       v
  +--- SUCCESS CALLBACKS (after response) ---+
  |  - Record latency                        |
  |  - Update token usage                    |
  |  - Send to Langfuse/OTEL/Datadog         |
  |  - Update Router metrics                 |
  +------------------------------------------+

  If error:
  +--- FAILURE CALLBACKS (after error) ------+
  |  - Log the error                         |
  |  - Trigger cooldown logic                |
  |  - Send alerts (Slack, PagerDuty)        |
  +------------------------------------------+
```

For streaming, callbacks fire **once** at the end (not per-chunk), with the complete assembled response.

---

## Putting It All Together

Here's the complete lifecycle of a single request through the proxy:

```
  HTTP POST /v1/chat/completions
  {"model": "gpt-4", "messages": [...], "stream": true}
       |
       v
  [1] AUTH: Validate API key, check budgets, check model access
       |
       v
  [2] PROCESS: Apply overrides, inject metadata, run guardrails
       |
       v
  [3] CACHE CHECK: Is this request cached? (if caching enabled)
       |  YES -> return cached response
       |  NO  -> continue
       v
  [4] ROUTER: Pick best deployment for "gpt-4"
       |  - Filter unhealthy/cooled-down deployments
       |  - Apply load balancing strategy
       |  - Select: azure/gpt-4-deployment-1
       v
  [5] RETRY WRAPPER: If this fails, try again
       |
       v
  [6] PROVIDER CALL: HTTP to Azure OpenAI API
       |
       v
  [7] STREAMING: Wrap response in CustomStreamWrapper
       |  - Normalize chunks
       |  - Handle mid-stream fallback if needed
       v
  [8] CACHE STORE: Save response for next time
       |
       v
  [9] CALLBACKS: Log success, update metrics, track costs
       |
       v
  [10] RESPONSE: SSE stream back to client
       |
       v
  Done.
```

---

## Key Source Files

For those reading the code:

| File | What's in it |
|------|-------------|
| `litellm/main.py` | `completion()` and `acompletion()` — main entry points |
| `litellm/utils.py` | `@client` decorator — wraps every call with caching, callbacks, budget checks |
| `litellm/router.py` | `Router` class — deployment selection, retries, fallbacks, load balancing |
| `litellm/router_strategy/` | Load balancing strategies (shuffle, latency, usage, cost, least-busy) |
| `litellm/router_utils/cooldown_cache.py` | Tracks failed deployments in cooldown |
| `litellm/router_utils/cooldown_handlers.py` | Decides when to cooldown a deployment |
| `litellm/router_utils/fallback_event_handlers.py` | Fallback logic (try next model) |
| `litellm/litellm_core_utils/streaming_handler.py` | `CustomStreamWrapper` — normalizes streaming chunks |
| `litellm/litellm_core_utils/litellm_logging.py` | `Logging` class — callback lifecycle |
| `litellm/proxy/proxy_server.py` | HTTP endpoints for the proxy |
| `litellm/proxy/auth/user_api_key_auth.py` | API key authentication |
| `litellm/proxy/hooks/parallel_request_limiter_v3.py` | Rate limiting |
| `litellm/proxy/common_request_processing.py` | Proxy request processing pipeline |
| `litellm/proxy/route_llm_request.py` | Routes proxy requests to Router or direct calls |
