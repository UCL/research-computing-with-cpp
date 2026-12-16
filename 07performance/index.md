---
title: "Week 7: Performance Programming"
---

## Week 7: Overview 

This week we will introduce two important models of parallel programming common in high-performance scientific computing. These are _shared memory_ parallel programming, using OpenMP, and _distributed memory_ parallel programming via message passing, using OpenMPI. We will introduce the differences between these models, the basics of how to program them, and some common pit-falls of each. 

1. [Memory management and caching](sec02Memory.html)
    - Memory bound problems. 
    - How memory is structured in a typical machine.
    - Speed of different kinds of memory access.
    - Cache structure and operation. 
    - Writing algorithms to effectively exploit the cache. 

