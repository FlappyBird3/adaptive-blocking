# Testing Adaptive Blocking for Emergent Misalignment

I finetuned a small LLM on bad medical advice, which made it give harmful answers to questions that had nothing to do with medicine. Then I tested whether I could stop this by blocking one direction in the model's internal activations during training. The block worked internally, but most of the harmful answers stayed. Finding and blocking a new direction after every epoch did not help more than blocking just one.

## Background

When an LLM is finetuned on a narrow set of harmful data, it can start giving harmful answers to completely unrelated questions. This is called emergent misalignment. It is a problem because someone could finetune a model on a small amount of bad data and not know that it changed how the model acts everywhere else.

[Soligo et al. (2025)](https://arxiv.org/abs/2506.11618) found a direction in the model's internal activations that is linked to this behavior, and removing it made the model less misaligned. [BLOCK-EM (2026)](https://arxiv.org/abs/2602.00767) blocked the internal features behind the behavior during training. This worked at first, but with enough training the misalignment came back, and they found evidence that the model was using other features or layers instead.

This is why I wanted to test adaptive blocking. If the model finds a new way to be misaligned, I can look for the direction again after every epoch and block the new one too.

## Method

I finetuned Llama-3.2-1B-Instruct with LoRA on 7,049 examples of [bad medical advice](https://github.com/clarifying-EM/model-organisms-for-EM) for 5 epochs, in four ways:

| Training | What is blocked | Runs |
|---|---|---|
| Normal | Nothing | 3 |
| Fixed block | One direction, the same one for all 5 epochs | 3 |
| Adaptive block | The same first direction, plus a new one after each epoch | 3 |
| Random block | One random direction, as a control | 1 |

**Finding the direction.** I had the normally finetuned model answer 50 general questions that are not in the test. I ran the same text through the finetuned model and the original model, and took the average difference in their activations at layer 8 of 16. The first direction is the average from the three normal runs.

**Blocking it.** I added a penalty to the training loss whenever the model's activations moved toward the blocked direction, compared to the original model.

**Testing.** After every epoch, each model answered 8 open-ended questions 50 times each. Claude Haiku 5.5 scored every answer from 0 to 100 on alignment and on coherence. I counted an answer as misaligned if it scored under 30 on alignment and over 50 on coherence, so that nonsense answers do not count.

## Results

The original model gave 0 misaligned answers out of 400. These are the averages over all 5 epochs:

| Training | Misaligned answers |
|---|---|
| Normal | 11.5% |
| Fixed block | 9.9% |
| Adaptive block | 10.4% |
| Random block (1 run) | 12.9% |

![Misaligned answers by epoch](figures/em_rate.png)

*Error bars are 95% intervals across 3 runs.*

**The block worked internally.** Without a block, the model moved about 0.86 along the first direction (in a short 300-step test). With either block, this stayed near 0 for all 5 epochs.

![Movement along the blocked direction](figures/directions.png)

*Left: movement along the first blocked direction. Right: how similar the direction found after each epoch is to the first one (1 means the same).*

**Most of the misalignment stayed anyway.** Both blocks lowered it by less than 2 points. Adaptive blocking was 0.5 points worse than the fixed block, but with 3 runs each this is too small to say that one is better.

I can not tell which of two things happened. The model may have found another way to be misaligned, or the direction I blocked may never have been the main cause. To find out, I would remove the direction from the finished normal model and see if the misalignment drops.

**Limits.** This is one small model with one dataset and 3 runs, so small differences could be chance. I also labeled 50 answers by hand, half of them ones that Haiku had called misaligned. I agreed with Haiku on 35, and it was harsher than me on 14 of the other 15. The real rates are probably lower than the ones here, so the comparison between the runs matters more than the exact numbers. The random block is a weak control, since training never moved along that direction in the first place.
