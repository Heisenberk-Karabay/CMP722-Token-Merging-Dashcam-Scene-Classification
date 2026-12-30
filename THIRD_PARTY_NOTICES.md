# Third-party notices

| Work | Used in | License |
|---|---|---|
| [Token Merging (ToMe)](https://github.com/facebookresearch/ToMe), Copyright (c) Meta Platforms, Inc. and affiliates; Bolya et al., ICLR 2023 | `src/dcr/tome.py` closely follows `tome/merge.py` and `tome/utils.py`; changed: port to timm >= 1.0, fused attention kernel, refactoring | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (attribution, non-commercial; provided without warranties) |
| [timm](https://github.com/huggingface/pytorch-image-models), Ross Wightman | The attention and block classes in `src/dcr/tome.py` subclass timm's and follow their forward passes; pretrained weights are downloaded at run time | Apache License 2.0 (check each weight's model card) |
| [BDD100K](https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst), Copyright (c) 2018 The Regents of the University of California | Training and test data, not included here, except the names and labels of 30 frames in `outputs/label_audit.csv` (our predictions and verdicts were added) | Educational, research and not-for-profit use; the notice must stay with copies |
| CLIP (OpenAI) and SigLIP 2 (Google) weights | Downloaded at run time; not included here | See their model cards |

## BDD100K license (applies to `outputs/label_audit.csv`)

Copyright ©2018. The Regents of the University of California (Regents). All Rights Reserved.

THIS SOFTWARE AND/OR DATA WAS DEPOSITED IN THE BAIR OPEN RESEARCH COMMONS REPOSITORY ON 1/1/2021

Permission to use, copy, modify, and distribute this software and its documentation for educational, research, and not-for-profit purposes, without fee and without a signed licensing agreement; and permission to use, copy, modify and distribute this software for commercial purposes (such rights not subject to transfer) to BDD and BAIR Commons members and their affiliates, is hereby granted, provided that the above copyright notice, this paragraph and the following two paragraphs appear in all copies, modifications, and distributions. Contact The Office of Technology Licensing, UC Berkeley, 2150 Shattuck Avenue, Suite 510, Berkeley, CA 94720-1620, (510) 643-7201, otl@berkeley.edu, http://ipira.berkeley.edu/industry-info for commercial licensing opportunities.

IN NO EVENT SHALL REGENTS BE LIABLE TO ANY PARTY FOR DIRECT, INDIRECT, SPECIAL, INCIDENTAL, OR CONSEQUENTIAL DAMAGES, INCLUDING LOST PROFITS, ARISING OUT OF THE USE OF THIS SOFTWARE AND ITS DOCUMENTATION, EVEN IF REGENTS HAS BEEN ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

REGENTS SPECIFICALLY DISCLAIMS ANY WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE. THE SOFTWARE AND ACCOMPANYING DOCUMENTATION, IF ANY, PROVIDED HEREUNDER IS PROVIDED "AS IS". REGENTS HAS NO OBLIGATION TO PROVIDE MAINTENANCE, SUPPORT, UPDATES, ENHANCEMENTS, OR MODIFICATIONS.
