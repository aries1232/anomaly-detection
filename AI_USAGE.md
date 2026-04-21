# AI Tool Usage Documentation

## Overview

I used AI tools such as Claude and Gemini as collaborative assistants during this project, not as substitutes for my own thinking. I handled the core reasoning myself: defining the problem, deciding how to approach anomaly detection, evaluating tradeoffs, interpreting the results, and validating whether the outputs made sense for the EV charging domain.

My objective in using AI was to accelerate understanding and unblock implementation details while keeping the critical analysis and decision-making in my hands.

---

## Tools Used

- Claude (Anthropic)
- Gemini (Google)

Both were used selectively to help me think through unfamiliar details, clarify technical concepts, and assist with some coding steps.

---

## How I Used AI

### Problem understanding and conceptual support

I used AI to help me understand certain parts of the problem more quickly, especially when I wanted to pressure-test my thinking or confirm that I was framing the anomaly detection setup correctly.

This included:

- Understanding why this problem should be treated as unsupervised anomaly detection rather than supervised classification
- Clarifying how EV charging relationships such as power, voltage, current, and energy could be translated into useful engineered features
- Comparing possible modeling approaches such as Isolation Forest, One-Class SVM, DBSCAN, and autoencoders
- Thinking through why system error codes should not automatically be treated as ground-truth anomaly labels

The important point is that AI helped me understand the space, but I made the actual decisions about what approach to use and why.

### Critical reasoning and decision-making

The most important thinking in this project was done by me. That included:

- Deciding how to frame the anomaly detection problem
- Choosing which signals and derived features were actually meaningful
- Interpreting model behavior against the dataset rather than accepting generic recommendations
- Judging whether outputs were credible from both a data and domain perspective
- Deciding what belonged in the final methodology and what should be excluded

AI was useful here as a collaborative tool, but I was responsible for the critical analysis, final judgment calls, and overall direction.

### Implementation support

I also used AI to help with some of the more tactical implementation steps. In particular, it helped me:

- Understand how to structure parts of the pipeline cleanly
- Debug issues when notebook state or merges caused problems
- Write some of the visualization code more efficiently
- Review certain code paths for edge cases or potential mistakes

This made development faster, but I still reviewed, adapted, and validated the code before keeping it.

### Visualization and code assistance

Some of the visualization code and a few implementation details were developed with AI assistance. I used that support mainly to speed up coding, not to outsource interpretation. I still decided what the charts needed to show, what comparisons mattered, and what story the results were actually telling.

### Report and communication support

AI also helped me refine how I explained the work. It was useful for improving phrasing, organizing findings, and turning technical analysis into a clearer narrative. The underlying observations, conclusions, and reasoning were still mine.

---

## Where AI Was Most Helpful

- Helping me quickly understand unfamiliar or ambiguous concepts
- Acting as a second-pass reasoning partner when I wanted to test my assumptions
- Speeding up portions of coding, especially visualizations and debugging
- Helping structure explanations and communicate results more clearly

---

## Areas Where AI Struggled

AI was helpful, but it had clear limitations in this project:

- It could not know dataset-specific truths without me actually running the code and inspecting the data
- It could suggest modeling options, but it could not decide the correct feature set, thresholds, or final approach from the real distributions alone
- It could help write visualization code, but it could not determine which findings were actually important or defensible
- It could not directly observe notebook state, intermediate variables, or execution context unless I tested those things myself
- It sometimes produced suggestions that were plausible in general but too generic for this specific EV charging anomaly detection task

Because of these limitations, I relied on AI for support, but not for final judgment and use as a collaborative tool.

---

## What I Kept Ownership Of

I want to be explicit that AI did not replace my analytical work. I personally handled:

- The core problem framing
- The most critical thinking and tradeoff analysis
- The interpretation of dataset-specific behavior
- The final modeling and feature decisions
- The judgment about whether outputs were valid and defensible

In other words, AI supported the process, but I did the thinking that mattered most.

---

## How I Validated AI-Assisted Work

I did not treat AI outputs as automatically correct. Any code or suggestion I used was checked by me through:

1. Reading and understanding it before using it
2. Running it against the actual dataset
3. Inspecting outputs for correctness and sanity
4. Comparing results against domain expectations and project goals
5. Modifying or rejecting suggestions when they did not fit the problem well
6. Verifying that the logic matched the methodology I had decided on

AI was used as a collaborative tool to improve speed and clarity, while I retained responsibility for the technical quality and final decisions.
