---
title: Architecture
---

# Introductory CPU Architecture

CPUs have become extremely complex over the years, boasting an every increasing set of features designed to make processing more efficient. For most programming purposes though, we can retain a fairly straightforward model of how a CPU works, and continue to work a high level with the real hardware mostly abstracted away. This is not just a hand-waving away of complexity however: CPUs provide an _instruction set architecture_ (ISA), which essentially provides an abstract model for how the CPU will behave when provided with particular instructions. Different x86 processors may have different hardware implementations, whilst still providing the same ISA, and therefore still producing the same results with the same instructions. It is analagous to the relationship between C++ code and compiled machine code: the compiler provides guarantees about the behaviour of machine code based on the provided C++ program, but different compilers may implement it slightly differently or implement different optimisations. 

## Register Machines

The abstract model of the CPU is a kind of _register machine_; for our purposes a register can be thought of as a special location on the CPU where machine operations can be performed on data. (A CPU will generally have many registers!) 

## Some Hardware Optimisations Worth Knowing