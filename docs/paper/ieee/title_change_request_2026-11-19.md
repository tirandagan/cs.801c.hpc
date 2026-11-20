**Status: sent by the author, and the chairs approved the title change (reported by the author on
2026-11-20).** The text below is the draft of 2026-11-19, with its placeholders; the letter as sent
may differ.

---

**Subject:** IWBDR-6 paper [paper number]: request to revise the title for the camera-ready version

Dear IWBDR-6 Workshop Chairs,

We are preparing the camera-ready version of our IWBDR-6 paper [paper number], submitted under the
title

> Error-Bounded 8-Bit Codes for Certified Top-10 Embedding Search on a GPU

We ask your permission to publish it under a revised title:

> Certified Rescore Windows From Error-Bounded 8-Bit Quantization for Exact Embedding Search on a GPU

The method, the experiments, the data and the authors are unchanged. The request comes from the
reviews. Three of the reviewers' points cannot be answered in the text while the title still says
otherwise.

1. **"Top-10" limits a result that is general (Reviewer 2).** Reviewer 2 asked how the accuracy
   changes "if we go to top 20, top 30." The guarantee in the paper holds for any K, and the data we
   had already recorded cover K from 1 to 100, with the exact result returned for every query at each
   value. The revised paper reports this. The GPU timing remains at K = 10, and the paper says so.
2. **"8-Bit Codes" does not name the technique (Reviewers 1 and 3).** Reviewer 1 wrote that "8-bit SZ
   code" should be "8-bit quantization code," because we use only the quantizer of SZ. Reviewer 3
   described the code as "simple int8 quantization around the mean." We agree with both, and the
   revised paper uses that name throughout.
3. **The title did not name the contribution (Reviewer 3).** Reviewer 3 wrote: "What is new is using
   the error bound to decide how many rows to rescore. The paper should say that plainly." The rows
   that the error bound selects for rescoring are what we call the certified rescore window, and those
   are now the first words of the title.

The change does not widen the paper's claims. It removes a limit that our data do not have, and it
names the technique and the contribution as the reviewers did.

If you approve, we will use the new title in the camera-ready PDF and source, on the IEEE copyright
form and in the registration. Please tell us if the title in the submission system must be updated as
well, or if you would prefer that the title stay as submitted. The camera-ready files are due on
23 November, so a reply by Saturday, 21 November, would let us sign the copyright form with the right
title.

Thank you for your time, and for the reviewers' careful reading.

Sincerely,

Tiran Dagan, with William Eiers and Xiaodong Yu
School of Computing, Stevens Institute of Technology
