# LiteLLM Caching System

## What Is Caching?

Imagine you ask a coworker the same question every morning: "What's the server status?" After a while, they start writing the answer on a sticky note. Next time you ask, they just point at the note instead of checking again.

That's caching. LiteLLM does the same thing with LLM requests:

1. You ask GPT-4: "Summarize this document."
2. GPT-4 responds. LiteLLM saves the response.
3. You ask the same question again. LiteLLM returns the saved response instantly — no API call, no cost, no wait.

**Why bother?**
- **Saves money** — fewer API calls to paid providers
- **Faster responses** — cached replies come back in milliseconds
- **Less load** — reduces traffic to upstream LLM providers

---

## Quick Start

Enable caching in 3 lines:

```python
import litellm
from litellm.caching import Cache

# Step 1: Turn on caching (in-memory, zero config)
litellm.cache = Cache(type="local")

# Step 2: Make a request — first call hits the LLM
response1 = await litellm.acompletion(model="gpt-4", messages=[{"role": "user", "content": "Hi"}])

# Step 3: Same request again — instant, free, from cache
response2 = await litellm.acompletion(model="gpt-4", messages=[{"role": "user", "content": "Hi"}])
```

That's it. The rest of this doc explains what's happening under the hood.

---

## How It Works — The Big Picture

```
    You call litellm.acompletion(...)
                |
                v
    +-----------------------------+
    |  "Have I seen this exact    |
    |   request before?"          |
    +-----------------------------+
           /              \
          /                \
     YES                   NO
      |                      |
      v                      v
  +----------+        +-------------+
  | Return   |        | Call the    |
  | saved    |        | real LLM    |
  | response |        | (OpenAI,    |
  | instantly|        | Anthropic,  |
  +----------+        | etc.)       |
                      +-------------+
                            |
                            v
                      +-------------+
                      | Save the   |
                      | response   |
                      | for next   |
                      | time       |
                      +-------------+
```

The component that handles all this is called `LLMCachingHandler`. It sits between your code and the LLM provider, checking the cache before every call and saving results after.

---

## How LiteLLM Decides If Two Requests Are "The Same"

LiteLLM builds a **cache key** — a unique fingerprint for each request. Two requests get the same fingerprint only if they're identical.

Here's how the fingerprint is made:

```
  Your request:
  { model: "gpt-4", messages: [...], temperature: 0.7 }
                |
                v
  +---------------------------------+
  | Step 1: Keep only LLM params    |
  |   (drop internal flags, etc.)   |
  +---------------------------------+
                |
                v
  +---------------------------------+
  | Step 2: Figure out model name   |
  |   "gpt-4" or a caching group   |
  +---------------------------------+
                |
                v
  +---------------------------------+
  | Step 3: Smash into one string   |
  |   "model:gpt-4|msgs:[...]|     |
  |    temp:0.7"                    |
  +---------------------------------+
                |
                v
  +---------------------------------+
  | Step 4: Hash it (SHA-256)       |
  |   -> "a1b2c3d4e5f6..."         |
  +---------------------------------+
                |
                v
        This is your cache key
```

**What this means for you:**
- Same model + same messages + same parameters = **cache hit**
- Changing even one parameter (like temperature) = **cache miss** (new key)
- Different model names with the same content = **cache miss** (unless you set up caching groups)

---

## Where Cached Responses Are Stored (Backends)

LiteLLM supports 9 places to store cached responses. Pick one based on your needs:

### 1. In-Memory (easiest to start with)

```python
litellm.cache = Cache(type="local")
```

- Stores responses in a Python dictionary in your process's memory
- **Pros**: Zero setup, fastest reads (microseconds)
- **Cons**: Lost when your process restarts. Not shared across multiple servers.
- **Limits**: 200 items max, 10-minute default expiry, 1MB per item

### 2. Redis (most popular for production)

```python
litellm.cache = Cache(
    type="redis",
    host="localhost",
    port=6379,
    password="my-password"
)
```

- Stores responses in a Redis server
- **Pros**: Survives restarts, shared across servers, fast
- **Cons**: Requires a running Redis server

### 3. Redis Semantic (smart matching)

```python
litellm.cache = Cache(
    type="redis_semantic",
    host="localhost",
    port=6379,
    similarity_threshold=0.8,
    embedding_model="text-embedding-ada-002"
)
```

- Matches similar (not just identical) prompts using vector math
- "What's the capital of France?" matches "capital of France?" if they're 80%+ similar
- See the [Semantic Caching](#semantic-caching) section below

### 4. Qdrant Semantic

Same idea as Redis Semantic, but uses [Qdrant](https://qdrant.tech/) as the vector database.

### 5–7. Cloud Storage (S3, GCS, Azure Blob)

```python
# AWS S3
litellm.cache = Cache(type="s3", s3_bucket_name="my-cache-bucket")

# Google Cloud Storage
litellm.cache = Cache(type="gcs", gcs_bucket_name="my-cache-bucket")

# Azure Blob Storage
litellm.cache = Cache(type="azure_blob", azure_blob_container="my-container")
```

- Stores responses as files in cloud storage
- **Pros**: Cheap, durable, huge capacity
- **Cons**: Slower reads (hundreds of ms). Best for long-term caching, not real-time.

### 8. Disk (local files)

```python
litellm.cache = Cache(type="disk", disk_cache_dir="./my_cache")
```

- Stores responses as files on your local filesystem
- **Pros**: Survives restarts, no external service needed
- **Cons**: Not shared across servers

---

## Two-Tier Caching (Memory + Redis Together)

When you use Redis, LiteLLM automatically adds an in-memory layer in front of it. This gives you the best of both worlds:

```
  Request arrives
       |
       v
  +------------------+
  | Check MEMORY     |  <-- super fast (microseconds)
  | (in your process)|
  +------------------+
       |
       | not found
       v
  +------------------+
  | Check REDIS      |  <-- fast (milliseconds)
  | (shared server)  |
  +------------------+
       |
       | found!
       v
  +------------------+
  | Copy to MEMORY   |  <-- save a copy locally
  | for next time    |      so next request is even faster
  +------------------+
       |
       v
  Return response

  -----

  When saving a new response:
  +------------------+
  | Save to MEMORY   |  <-- both get a copy
  +------------------+
  | Save to REDIS    |
  +------------------+
```

**Why?** Most requests hit the same few models repeatedly. Memory caching makes those instant. Redis makes sure all your servers share the same cache.

---

## Streaming Responses

When you use `stream=True`, the LLM sends back the response in small pieces (chunks), not all at once. Caching still works, but with an extra step:

### First Request (Cache Miss)

```
  You: stream=True, "Tell me a joke"
       |
       v
  LLM sends:  [chunk1] [chunk2] [chunk3] [done]
       |
       v
  LiteLLM collects all chunks into one complete response
       |
       v
  Saves the complete response in cache
       |
       v
  Returns chunks to you as they arrive (normal streaming)
```

### Second Request (Cache Hit)

```
  You: stream=True, "Tell me a joke"  (same request)
       |
       v
  LiteLLM finds cached response
       |
       v
  Splits it back into chunks
       |
       v
  Returns chunks to you as if streaming from the LLM
       (you can't tell the difference!)
```

---

## Embedding Batch Caching

Embeddings are special because one request can have many inputs. LiteLLM caches each input separately:

```
  Request: embed(["hello", "world", "foo"])
       |
       v
  Check cache for each input:
    "hello" -> FOUND in cache (skip)
    "world" -> NOT in cache (need to call API)
    "foo"   -> FOUND in cache (skip)
       |
       v
  Only send ["world"] to the API
       |
       v
  Merge cached results + fresh result
       |
       v
  Return combined response
```

This means if you embed 100 texts and 90 are cached, you only pay for 10 API calls.

---

## Semantic Caching

Regular caching requires **exact** matches. Semantic caching uses **meaning** instead.

```
  Regular cache:
    "What is the capital of France?"  ->  exact match only
    "capital of France?"              ->  MISS (different string)

  Semantic cache:
    "What is the capital of France?"  ->  converted to a vector
    "capital of France?"              ->  also converted to a vector
                                        vectors are 94% similar
                                        threshold is 80%
                                        ->  HIT!
```

**How it works:**
1. Your prompt gets converted to a list of numbers (a "vector") using an embedding model
2. LiteLLM searches for cached vectors that are close to yours
3. If the similarity score is above your threshold, it returns the cached response

**Setup:**

```python
litellm.cache = Cache(
    type="redis_semantic",
    host="localhost",
    port=6379,
    similarity_threshold=0.8,       # 0.0 = any match, 1.0 = exact match only
    embedding_model="text-embedding-ada-002"  # model for converting text to vectors
)
```

**When to use it:**
- Your users ask similar but not identical questions
- You want to cache paraphrased versions of the same query
- You're okay with approximate matches (not 100% exact)

**When NOT to use it:**
- Exact matches matter (e.g., code generation, structured data extraction)
- You need deterministic, reproducible results

---

## Controlling Cache Behavior Per Request

You can override caching for individual requests:

```python
# Skip reading cache, but still save the result
response = await litellm.acompletion(
    model="gpt-4",
    messages=[...],
    cache={"no-cache": True}
)

# Skip saving to cache, but still read if available
response = await litellm.acompletion(
    model="gpt-4",
    messages=[...],
    cache={"no-store": True}
)

# Set a custom expiry time (in seconds)
response = await litellm.acompletion(
    model="gpt-4",
    messages=[...],
    cache={"ttl": 300}  # expire after 5 minutes
)

# Use a namespace to isolate caches per user/tenant
response = await litellm.acompletion(
    model="gpt-4",
    messages=[...],
    cache={"namespace": "user-123"}
)
```

### What's TTL?

TTL stands for "Time To Live" — how long a cached response stays valid before it expires.

```
  12:00 PM  Response cached (TTL = 5 minutes)
       |
       |  12:01 PM  Request arrives -> found in cache -> return it
       |  12:03 PM  Request arrives -> found in cache -> return it
       |  12:06 PM  Request arrives -> EXPIRED! -> call LLM again
       v
  12:06 PM  Fresh response cached (new 5-minute window)
```

### TTL Priority

If multiple TTLs are set, the most specific one wins:

```
  Per-request TTL     cache={"ttl": 300}           <- highest priority
        |
        v
  Per-backend TTL     Cache(type="redis", ttl=120)
        |
        v
  Global TTL          litellm.default_in_memory_ttl = 600
        |
        v
  Hardcoded default   InMemory: 600s | Redis: 60s  <- lowest priority
```

---

## What Happens When Cache Is Full? (Eviction)

In-memory cache has a size limit (default: 200 items). When it's full, something has to go:

```
  Cache is full (200 items)
       |
       v
  +----------------------------------+
  | Find the entry closest to        |
  | expiring anyway (earliest TTL)   |
  +----------------------------------+
       |
       v
  Remove it to make room for the new entry
```

This is like cleaning out your fridge — you throw out the thing that's about to expire first.

Redis doesn't need this — it handles its own memory management.

---

## Circuit Breaker (Protecting Against Redis Failures)

If your Redis server goes down, LiteLLM doesn't want every request to hang waiting for a timeout. The circuit breaker handles this:

```
  NORMAL MODE (CLOSED):
  All requests go to Redis as usual
       |
       | Redis fails N times in a row
       v
  PROTECTION MODE (OPEN):
  All requests SKIP Redis entirely (instant fail)
  Falls back to in-memory cache only
       |
       | Wait a bit (recovery timeout)
       v
  PROBE MODE (HALF_OPEN):
  Try one request to Redis
       |
       +-- Works? -> Back to NORMAL
       +-- Fails? -> Back to PROTECTION
```

**What you experience:** If Redis dies, your app keeps working. Cached responses from memory are still returned. When Redis comes back, it automatically reconnects.

---

## Which Call Types Support Caching?

Caching works with these LiteLLM functions:

| Function | What it does |
|----------|-------------|
| `completion` / `acompletion` | Chat completions (most common) |
| `embedding` / `aembedding` | Text embeddings |
| `text_completion` / `atext_completion` | Legacy text completions |
| `transcription` / `atranscription` | Audio transcription (e.g., Whisper) |
| `rerank` / `arerank` | Reranking results |
| `responses` / `aresponses` | Responses API |

---

## Proxy Server Cache Features

If you're running the LiteLLM proxy server, you get extra cache management endpoints:

| Endpoint | What it does |
|----------|-------------|
| `GET /cache/ping` | Check if cache is healthy |
| `POST /cache/delete` | Delete specific cached entries |
| `POST /cache/flushall` | Clear the entire cache |
| `GET /cache/redis/info` | See Redis server stats |

---

## Glossary

| Term | Meaning |
|------|---------|
| **Cache hit** | Found a saved response — no LLM call needed |
| **Cache miss** | No saved response found — must call the LLM |
| **TTL** | Time To Live — how long a cached entry lasts before expiring |
| **Eviction** | Removing old entries when the cache is full |
| **Backend** | Where cached responses are stored (memory, Redis, S3, etc.) |
| **DualCache** | Two-tier cache: fast memory + persistent Redis |
| **Circuit breaker** | Safety mechanism that skips Redis when it's failing |
| **Semantic cache** | Cache that matches similar (not just identical) prompts |
| **Vector** | A list of numbers representing the "meaning" of text |
| **Similarity threshold** | How close two vectors must be to count as a match (0.0–1.0) |
| **Namespace** | A prefix that isolates cache entries (e.g., per user or team) |
| **Cache key** | A unique fingerprint for a request, used to look up cached responses |

---

## Key Source Files

For those reading the code:

| File | What's in it |
|------|-------------|
| `litellm/caching/caching.py` | Main `Cache` class — creates backends, generates keys, reads/writes |
| `litellm/caching/caching_handler.py` | `LLMCachingHandler` — plugs caching into LLM calls |
| `litellm/caching/dual_cache.py` | `DualCache` — memory + Redis combo |
| `litellm/caching/in_memory_cache.py` | `InMemoryCache` — Python dict with TTL and eviction |
| `litellm/caching/redis_cache.py` | `RedisCache` — Redis with circuit breaker |
| `litellm/caching/redis_semantic_cache.py` | `RedisSemanticCache` — vector similarity via Redis |
| `litellm/caching/s3_cache.py` | `S3Cache` — AWS S3 backend |
| `litellm/caching/disk_cache.py` | `DiskCache` — local filesystem backend |
| `litellm/types/caching.py` | Enums and type definitions for caching |
