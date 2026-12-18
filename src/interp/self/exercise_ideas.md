Great idea, and that table is a good first exercise: everything you need is already in your notebook. I won't show the code unless you ask.

## Exercise 1: rebuild the table

For each of the 80 `prompts` and each of the 4 heads, find the head's **top word** and count it as right, wrong or other.

**The rule I used:** `'Sue'` and `' Sue'` count as the same name, so remove the space before comparing. Without that, your numbers will be different from mine.

**Hints, only if you're stuck:**

1. `votes` already does most of it. What if it **returned** the top word instead of printing five?
2. Each item in `prompts` already holds the text, the right name and the wrong name.
3. `Counter` from `collections` is handy for the counting.

**Check:** each row must add up to 80, and L6H2 should be 76 / 0 / 4.

## Three more, if you want them

All of these use `grids`, the `[80, 8, 8]` tensor from step 4, so you don't need to run the model again.

**Exercise 2: who wins each prompt?** For each prompt, find the head with the biggest push, then count how often each head wins.
_Check:_ only 3 different heads ever win, and one of them wins 39 times.

**Exercise 3: who pushes the wrong way?** For each of the 4 heads, count the prompts where its push is negative.
_Check:_ L6H2 has 0 and L7H5 has 12.

**Exercise 4: does the story matter?** Take each head's average push for each of the 4 stories. One head nearly stops working on one story: which head, and which story?
_Check:_ that head's average drops to about 0.18.

Exercise 1 is the hardest, so 2 and 3 make a good warm-up if you'd like one. Once those are done, Exercise 1 is worth comparing with Exercise 3: L7H5's top vote is the wrong name only 3 times, yet its push is negative 12 times. How can both be true?

Send `'` when you've finished one, or all of them, and I'll check your work. I'll check step 5 at the same time.
