# Redis Lua Atomic Scripts

## Atomicity

Redis runs a Lua script atomically, meaning no other command executes while the script runs. A rate limiter script can read the current count, decide, and increment in one atomic step. Atomic execution removes the race where two gateway instances both read the same count and both allow a request over quota.

## Server time

A Lua script should use Redis server time for refill calculations instead of client time. Client clocks can drift, and drift makes token refill inconsistent across gateway instances. Server time gives every instance the same clock for quota decisions.

## Script caching

Redis caches loaded Lua scripts by their SHA digest. Clients can call EVALSHA with the digest instead of sending the full script text on every request. If the script is not cached, Redis returns a NOSCRIPT error and the client loads the script again with SCRIPT LOAD.
