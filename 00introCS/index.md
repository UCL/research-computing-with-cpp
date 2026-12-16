---
title: "Preliminaries: Foundational Mathematics and Computer Science"
---

## Overview 

This course brings together students from different disciplines, with varying experience of programming and mathematics. It aims to help you make well-informed choices when developing research software. Some topics may therefore take a more computer science oriented approach than you have encountered before.

The following pages are intended to lay out the expectations that we have for students on this course. These pages will not contain all of the basics of programming from first steps - we do expect you to come in with prior programming experience - but address some of the most common problems and clarifies the expectations for exams. In this section (and this section only) we will give all examples in both C++ and Python. (You will notice that the examples are usually almost identical except that C++ requires you to write your types more explicitly, and there is some extra punctuation! This is not always the case, as the different functionalities of the languages will be become more apparent as we move forward, but you should find that your existing programming experience transfers onto modern C++ quite well despite the extra syntax.)

- [Preliminary Mathematics](./preliminaryMathematics.html): this page will list the mathematics that we expect you to understand by the time you come to the exam. Note that most of these are focussed on understanding broad concepts and mathematical notations; there is not an expectation to be able to do complex mathematics beyond what is required for the analysis of algorithms section of the course. This mathematical background is vital for being able to understand problem descriptions.
- [Basic Types](./basicTypes.html): this page gives an overview of some of the most common data types used in programming, giving their C++ versions. You should be familiar with their equivalents already in at least one programming language. 
- [Data Representation](./dataRepresentation.html): this page gives a preliminary overview of translating concepts into data that can be stored on a computer. This is generally assumed as a pre-requisite to the course as a foundation of programming technique, but some students may not have had to write their own data representations before so it is imperative that you understand how to do this. Writing data structures will be necessary for all forms of assessment.
- [Function Representation](./functionRepresentation.html): this is a special case of data representation where the object that we want to represent is some kind of function. There are a number of nuances based on the different kinds of functions we might talk about, and we expect some of the examples of function representation to be new to most students, so please make sure you are familiar with each of them. 


## Books You May Find Useful Throughout This Course

Below are some books that I recommend as being very useful for this couse and beyond, focussing on important foundations for those studying and working in scientific computing.

- **A Tour of C++**, Bjarne Stroustrup.
    - A short and very useful guide to the main features of modern C++. This course uses the C++17 standard, so make sure that your edition is recent enough (at least the second edition). 

- **Introduction to Algorithms**, Cormen, Leiserson, Rivest, & Stein. 
    - An invaluable guide to the most common algorithms and data structures in computer science, including compexity analysis. 

- **Numerical Recipes**, Press, Teukolsky, Vetterling, & Flannery.
    - An absolute classic text in scientific computing, it covers many algorithms across many domains. It has a concise introduction to floating point representation and arithmetic, which is used throughout to understand the precision and stability of numerical calculations. The third edition is available with code in C++, including a free online edition. 

- **Handbook of Floating Point Arithmetic**, Muller et al.
    - For those wanting more of a deep dive into numerical computing, this book covers just about everything you could want to know about floating point arithmetic including approaches to fast and accurate numerical algorithms, compilers, hardware and software implementation, and the evolution of floating point standards! 

- **An Introduction to Parallel Programming**, Peter S. Pacheco and Matthew Malensek.
    - A very nice, clearly written introduction to both shared memory programming with OpenMP and distributed memory programming with MPI. The examples in this book are in C, but this poses no real barrier to its utility for users of C++. 

- **Design Patterns: Elements of Reusable Object-Oriented Software**, Gamma, Helm, Johnson, and Vlissides.
    - A highly influential book in the world of OOP, this book is essentially a collection of common solutions to common problems, and these are useful to learn about. Approach this one thoughtfully though: many confusing code-bases have been created by the uncritical application of design patterns to situations that don't call for them. 
