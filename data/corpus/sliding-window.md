# Sliding Window Counter

## How it works

A sliding window counter estimates requests in the last window by combining the current fixed window count with a weighted part of the previous window count. The weight depends on how far the current time has moved into the current window. This approximation uses constant memory per key and avoids storing every request timestamp.

## Fixed window problem

A fixed window counter resets at a boundary, so a client can send a full quota at the end of one window and another full quota at the start of the next window. That boundary burst allows double the intended rate for a short time. A sliding window reduces this boundary problem because the previous window still contributes to the estimate.

## Tradeoffs

A sliding window log stores every timestamp and is exact, but memory grows with request volume. A sliding window counter is approximate but cheap, which makes it a good default for API gateways. The approximation error is small when traffic is steady and larger when traffic arrives in sharp spikes.
