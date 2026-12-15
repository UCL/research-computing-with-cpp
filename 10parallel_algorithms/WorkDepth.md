---
title: Work Depth Models and Parallel Strategy
---

# Work Depth Models

Work depth models are an approach to understanding how parallelisable a computation is in principle, using some of the ideas that we saw earlier when talking about algorithmic complexity. 

With a fixed number of processors, an algorithm may speed up but its complexity won't change, because a fixed number of processors can at best speed up a serial algorithm by a constant factor. 

When looking at the concept of parallelism in general it is often useful to consider what could be done if you had _infinitely many_ processors, and could therefore in principle do arbitrarily many computations in parallel. 

The limitations then reduce to the data dependencies in the algorithm itself: if one computation depends on the result of another, then these have to be done serially. Only independent computations can be done concurrently. 

The point of work-depth models is to understand these data dependencies. We can visualise these dependencies in terms of a **circuit diagram** which maps inputs and outputs of individual computations. Consider the following diagram:

![image](images/SimpleCircuit.png)

- Each box is a computation, we have given these the labels `a` to `f`. 
- Each arrow represents data flow i.e. input/output. The arrow into `a` represents an initial input. 

In this circuit diagram we can see, for example:
- `b` depends on the output of `a`, so cannot execute until `a` has. 
- `b`, `c`, and `d` can all occur in parallel since none of them depend on the outputs of the others. 
- The total number of computations here is 6. 
- Paths through this graph represent a series of computations that cannot be performed in parallel, e.g. $a \rightarrow b \rightarrow f$, or $a \rightarrow c \rightarrow e \rightarrow f$. 
    - This means we must take at least as much time as it takes to calculate 4 computations in series, since these are in a serial path. 

We can use these ideas to define two important quantities for parallel algorithms:
- **Work** ($W$) is the total number of computations that need to be done.
- **Depth** ($D$), also called _span_, is the length of the longest chain of computations, and represents how much of our algorithm must still happen in serial _even with infinite processors_.  

As we saw when looking at computational complexity, the actual amount of time taken and work done will depend on the time to do each of these computational steps. 

> In the example above, if the computation `b` takes a long time then the computation `c`, `d`, and `e` could all complete and the computation `f` will be waiting for `b` even though the other chains are longer. Usually however we are dealing with chains of computations often representing the same operations (such as arithmetic operations) so the limiting factor becomes the longest chain, but this is not always the case and the circuit diagram just represents the dependencies of each piece of the computation. 

As with our analysis of serial algorithms, it is more useful to use Big-O notation to look at how parallelism _scales_, in which case constant factors become irrelevant. 

Let's look at some concrete examples to understand what we mean. We will look at three related operations on lists: _map_, _reduce_, and _scan_. 

## Map

Map applies a (pure) function to every element of a list:

$\text{map} (f,  [x_0, ..., x_{n-1}]) = [f(x_0), ..., f(x_{n-1})]$.

We can see that every element of the output is independent of every other, since each only depends on one element of input. 

![image](images/MapCircuit.png)

Assume that each application of $f$ takes constant work and depth, independent of the list length.

- $W \in O(n)$
    - The work is just proportional to the number of elements because we do one computation per element. 
- $D \in O(1)$
    - The depth does not scale with the size of the input because all elements can be processed in parallel. 

Constant depth is a feature of so called "embarrassingly parallel" problems, where all computations are independent and you can just throw more computing power at them to speed them up. (With come caveats, but this is an idealised algorithm analysis!)

## Reduce

Reduce is used to calculate things like sums or products of lists. It applies an associative binary operation to the first pair of elements, and then takes the result and applies the binary operation to that result and the next element, and so on until the end of the list until we're left with a single value. For a binary operator $\bigoplus$:

$\text{Reduce}\,(\bigoplus, [x_0, x_1, ..., x_{n-1}]) = x_0 \bigoplus x_1 \bigoplus x_2 \bigoplus ... \bigoplus x_{n-1}$,

or, in terms of a binary function $f$:  
$\text{Reduce}\,(\bigoplus, [x_0, x_1, ..., x_{n-1}]) = f(f(...f(f(x_0, x_1), x_2)...), x_{n-1})$,

- Calculating a reduction with $+$ gives the sum of a list, and with $\times$ gives the product of a list. 

The simplest approach to a serial reduction would look like this:
```cpp
for(const auto &x : v)
{
    total = f(total, x);
}
```
- This has a **loop dependency**, where each iteration of the loop depends on the result of the previous. 
- This is why `parallel for` doesn't work well. Instead we have a `reduce` pragma in openMP. 

If there is a loop dependency here, then why are we able to parallelise this loop using a reduction clause? 

The trick is that our binary operator is (approximately) **associative**[^associativity].
- Associativity lets us change the grouping:
  $$
    (a\oplus b)\oplus c=a\oplus(b\oplus c).
  $$
- It does not necessarily let us swap the operands. That requires _commutativity_.
- OpenMP reductions do not generally guarantee the original order of combination, so an order-sensitive operation needs particular care.

[^associativity]: As we have already seen, floating point computation is **not** strictly associative for operations like `+` or `*`. This means that parallelising a sum or product of a list of floating point values can change the result of the sum, and you may even get slightly different results each time you run it depending on how the work is divided amongst threads at runtime. 

The loop dependency is a consequence of the way that the code was written, not the problem itself. With an associative operator, we can instead choose to do pairwise operations (e.g. summing a list by pairwise additions), as shown in the diagram below.

![image](images/ReduceCircuit.png)

- $W \in O(n)$
    - The work is linear in the size of the input list because there is still exactly $n-1$ applications of the operator. 
- $D \in O(\log n)$
    - The depth is $\log n$ because the number of operators to be applied halves at each level of the diagram. 

This kind of tree diagram is a common data dependency pattern, and places some limitations on the speed-up of our algorithm compared to our embarrassingly parallel problem. Even with infinite processors, we still can't do better than $O(\log n)$ serial computations! 

We can also see as we move down the tree that we have fewer operations to do in parallel at each stage. Depending on the size of this tree and the number of processors that you have, this means processing power may end up sitting idle which could be reallocated to other tasks elsewhere while this computation is still going on. (This isn't really going to be the case for something as rapid as an addition, but for workflows with similar tree like structures where computations take a long time, you can end up with resources sitting idle for significant amounts of time as you move down the tree.)

> Floating point `+` and `*` is, unlike real $+$ and $\times$, actually non-associative due to the representation issues that we talked about in previously in the course. Depending on the elements in the sum, using a pairwise addition could make the result more or less accurate than a summing them in a linear sequence. Consider, for example, the case of adding a large list of numbers of approximately the same size: pair-wise addition keeps partial sums similar in size and therefore minimises the rounding error as elements are added together, whereas a linear sum will accumulate into a single large sum variable with increasing rounding error as the difference between the sum and the individual elements grows. To achieve the most reliable numerical results, you need to understand the kinds of values you expect in your data and how they are arranged, or use special algorithms to manage the errors (like the compensated summations we have seen earlier). 

> You may also see `foldl` and `foldr`. These are variations for non-associative operators:  
$\text{foldl} \, (\bigoplus, [x_0, x_1, ..., x_{n-1}]) = (...((x_0 \bigoplus x_1) \bigoplus x_2) \bigoplus ... \bigoplus x_{n-1}) $  
$\text{foldr} \, (\bigoplus, [x_0, x_1, ..., x_{n-1}]) = (x_0 \bigoplus (x_1 \bigoplus (x_2 \bigoplus (... \bigoplus x_{n-1})))...) $
These data dependencies don't parallelise well because the order of application of the binary operator is fixed! 

## Scan

Scan is similar to reduce, but instead of returning a single scalar result it returns a list containing the cumulative result, for example a cumulative sum or cumulative product. Applying a Scan with $+$ to the list $[1,2,3,4,5]$ for example would give $[1,3,6,10,15]$. 

**Note that we have to be more careful of our order of operations now, since we need to find not just the total, but also the well defined sequence of sums from left to right.**

This is another case where it _looks_ like we have a severe loop dependency which would force us to work in series, but we can in fact parallelise this algorithm as well, _at the cost of repeating some work_. 

- It is not uncommon for parallel algorithms to have to repeat work in order to increase the independence of computations to allow for them to be done in parallel. This is where a more detailed work-depth analysis can be useful, to understand the trade offs that we expect to see. 

To find a parallel solution to this problem, let's start by using the same pairwise operations that we used for the reduction. We'll look at a summation with 8 elements, and rearrange the diagram so that the outputs that are already computed are clearly shown. 

![image](images/PartialScan.png)
- Inputs are marked $x_0 ... x_7$
- Outputs are marked $S_0 ... S_7$

We can see that the output indices 0, 1, 3, and 7 are computed as part of the pairwise sum process. 

We can see that there are gaps in our cumulative sum that need to be computed. We can also see that the gaps get progressively larger; in fact they double in size each time. (We can see the spacing double clearly by noting that in general indices $2^i - 1$ will be calculated by pairwise sums.)

The trick to this algorithm is to work out how to fill in the gaps. Let's start by filling in index 2, the first gap in our sequence. 

![image](images/PartialScan2.png)

- We need to add one more addition, which reuses our result for $S_1$ and adds $x_2$. 

Now let's try filling in the bigger gap between $S_3$ and $S_7$. We don't want to fill this in sequentially because then we'll just be back in the territory of algorithms and we'll end up with $O(n)$ depth. Instead, we want to construct a similar tree that we had before for the pairwise sum, but now with increasing nodes at each step. 

![image](images/PartialScan3.png)
- Note that when calculating $S_6$ we've re-used the result that we computed for $S_5$. 
- We can also spot a pattern here: there is a tree structure in the lower half of this graph for each gap that gets filled. 
    - At the lowest level, half of the outputs have an additional computation node. 
    - Above that, only half again need an extra node. 
    - This pattern continues up for larger gaps to fill in. 

So to do the parallel scan we find that we have 2 tree structures:
- Each does $O(n)$ work
- Each has depth $O(\log n)$

As a result this algorithm has:
- $W \in O(n)$
- $D \in O(\log n)$

So we can substantially improve the depth (and therefore time) over a serial algorithm with sufficient processing power, but we do approximately _double the total work_ of the serial approach. 

- As a result of the extra work done, having 2 processors tackle this job (using this approach) is unlikely to be very effective: the time you save doing things in parallel would be roughly cancelled out by all the duplicate work you're doing. 
- With four processors we might expect to get a benefit of roughly a factor of 2 on a large list (so most of our time is spent doing parallel computations), because we'll be doing twice as much work with four times the processing power. 