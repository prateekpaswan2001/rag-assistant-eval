# Webhooks, Queues and Idempotency

## Webhook retries

Webhook senders retry delivery when the receiver times out or returns an error. Retries mean the same event can arrive more than once. Receivers must expect duplicate deliveries as normal behaviour, not as an exception.

## Idempotency keys

An idempotency key is a unique id attached to an event so the receiver can process it exactly once. The receiver stores processed keys and returns the stored result for duplicates. Idempotency prevents double charging, double messaging, and double counting.

## Queues and backoff

A queue decouples receiving an event from processing it, so slow work does not block the webhook response. Failed jobs retry with exponential backoff and jitter. Jobs that keep failing move to a dead letter queue for manual inspection.
