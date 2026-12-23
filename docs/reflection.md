This project treats a language model as a component whose behaviour has to be measured. Each experiment records numbers and a trace, so a claim can be checked against a file.

Token counting showed why character-based guesses are not accounting. A real tokenizer plus the chat framing overhead is needed, and the reported usage remains the source of truth for cost. An estimate made before the call can only bound the output side.

For context, a larger window is not the same as reliable recall. Plain truncation is cheap but silently removes early facts. A sliding window is only useful if what leaves it is not needed later, which an agent cannot assume. Map-reduce reads every window, at the price of more calls and possible loss when a fact depends on several parts of the document.

For tool calling, the native interface removes the fragile step of extracting JSON from prose and links every result to its request through tool_call_id. The loop still has to validate arguments, answer every call, including failed ones, and stop after a fixed number of rounds.

Caching and routing need an accuracy check beside the spend figure. A cache key must include the model and settings. A semantic cache is riskier than an exact cache, because questions that look alike can need different answers, so its false-hit rate matters more than its hit rate.

The main limits are small evaluation sets, pattern-based grading and synthetic filler text. Next I would repeat each context cell several times, use a larger labelled evaluation set, report confidence intervals, and train the router on observed errors instead of keywords. For agent decisions I expect low temperature to be the safer default, but the sampling table from the real run should decide it, not habit.
