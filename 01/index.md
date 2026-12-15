---
title: "Introduction to C++"
---

## Course Outline

This is a broad course that will touch on many different topics in order to give you a strong foundation from which to make informed choices in the context of software engineering. To do this, we will need to not only develop an understanding of the C++ programming language itself, but also begin to understand the architecture of our computer systems and the formal analysis of programming problems and their solutions. 

1. Introduction to C++ and data representation.
2. The standard library, classes, and pointers.
3. The cmake build system, compiler optimisation, and testing.
4. Polymorphism: inheritance and templates.
5. Code structure, design patterns, and error mechanisms.
6. Libraries and tools.
7. Parallel models: shared memory (openMP) and distributed memory (MPI) parallelism.
8. Performance programming, cache behaviour, and parallel scaling.
9. Parallel programming strategies and asynchronous MPI.
10. Algorithm analysis: serial complexity and PRAM work-depth.

## Contents

This week we will introduce you to the basics of writing, compiling, and running a program using C++. We will go through most things for this class with live demonstrations, but you may find it helpful to read over the notes ahead of class anyway, and you can refer back to them throughout the course. 

In this section we also provide notes on how to use the **command line terminal** and **git** if you have not done so before. We will be using the terminal every week (including the first week) to compile and run programs, among other things, and Git is a version control system that we will use throughout the course and for your coursework assignments. Be sure to read these through if you are not familiar with either of these topics! 

- [Introduction to C++ and "Hello World" Program](./sec01IntroToCpp.html)
- [Further C++ Syntax](./sec02CppSyntax.html)
- [C++ Programs with Multiple Files](./sec03MultipleFiles.html)
- [Understanding Classes and Objects](./sec03ObjectOrientedProgramming.html)
    - Classes as user-defined types
    - Objects as instances of classes
    - Access Specifiers
    - Class Memory Layout
- [Terminal Commands Cheat Sheet](./UsingTheTerminal.html)
- [Version control with Git](./sec05Git.html)

## Useful References

- I'd highly recommend Bjarne Stroustrup's _A Tour of C++_. This comes in many different editions, covering different standards of the language, so try to use one from `C++17` onwards! This is available online from the UCL library services. 
- The [C++ core guidelines](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines) are a fantastic resource for learning more about writing good quality C++ code, and some of the nitty gritty details of the language that can easily trip people up. It's rather dense, so it's best to use this to search for answers to questions you already have than just trying to read it through!! 
- The [Google C++ style guide](https://google.github.io/styleguide/cppguide.html) is also interesting, and offers good explanations for their choices. If you do use this as a resource, **don't simply adopt their practices, but read their reasons first!** Some of their reasons will absolutely not apply to you and the projects that you work on, so make sure that you're always making informed choices. 
