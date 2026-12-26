# Token Bucket Rate Limiting

## How it works

A token bucket holds tokens up to a fixed capacity. Each request removes one token when the bucket has a token available. Tokens refill at a steady refill rate, so the long term request rate is capped while short bursts are allowed up to the capacity. If the bucket is empty, the request is rejected or delayed until enough tokens refill.

## Burst and fairness

Burst capacity is the main tuning knob of a token bucket. A large capacity lets a client send a sudden burst, which helps batch jobs but can overload a backend. A small capacity smooths traffic but rejects legitimate spikes. Per client buckets keep one noisy client from consuming the quota of every other client.

## Retry after

When a token bucket rejects a request, the server should return HTTP 429 with a Retry-After header. Retry-After tells the client how many seconds to wait before retrying. Clients should add jitter to the wait so many rejected clients do not retry at the same instant and create a thundering herd.
