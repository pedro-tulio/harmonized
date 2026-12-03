# Technical note for the original author

Starting from your pyAdMD v3.6.2, we corrected inconsistent reference frames and mass-weighted velocities in the existing harmonized alpha/beta implementation. The derivative preserves physical ENM mode labels and original system atom indices, propagates cutoffs through recalculation and restart, and strengthens reservoir tracking. It adds rigid Q tracking, synchronized trajectory recovery, and immutable initial mode combinations.

Isolated CUDA checks covered adaptation, checkpoint recovery and three matched alanine control protocols. At 0.1875 kcal/mol, 24 directions per protocol over 250 ps gave comparable Ramachandran coverage. This small system served as a software validation case. It does not establish a general benefit for beta diversification. The source version is an unofficial research derivative of yours.
