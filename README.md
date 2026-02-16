# comment-moderation
Automating content moderation for comments

The idea is to build a project that reads comments from reddit and flags the ones that are derogatory.

The comments considered will be in english for simplicity.

A small map/check-list will be created for cuss-words and the patterns. These comments will be checked against the LLM and assigned ranks.

There would be 3 ranks : 
1 - Accepted
2 - Doubtful
3 - Rejected 

Initially the focus will be on Accepted and Rejected ranks. If any of the comments are toxic in Accepted or if any of the acceptable comments seep into rejected, the system will have to be corrected.

The goal is to be able to flag as many toxic comments as possible. 

