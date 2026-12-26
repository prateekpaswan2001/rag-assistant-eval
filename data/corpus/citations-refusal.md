# Citations and Refusal in RAG

## Grounded answers

A grounded answer uses only facts from retrieved chunks and cites the chunk behind every claim. Citations let a reader verify the answer in seconds. Answers without citations force the reader to trust the model blindly.

## Refusal gate

A refusal gate abstains when retrieval evidence is weak, for example when the best chunk covers few query terms. Refusing is better than hallucinating a confident wrong answer. The gate threshold should be tuned on unanswerable questions in the evaluation set.

## Citation correctness

Citation correctness checks that the cited document actually contains the claimed fact. A correct answer with a wrong citation is still a failure for trust. Evaluation should score answer correctness and citation correctness as separate metrics.
