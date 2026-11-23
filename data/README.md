# Data provenance and licenses

| File | What it is | Source |
|---|---|---|
| `train/219.fasta`, `train/219.tsv` | 2,154 ncRNA records with GO annotations from UniProt-GOA release 219 and earlier | UniProt-GOA (CC BY 4.0) |
| `test/233.fasta`, `test/233.tsv` | 422 ncRNA records used as the independent test set: drawn from releases 225 ∪ 233 (233 dated 2026-06-02), sequence filtering performed during dataset construction | UniProt-GOA (CC BY 4.0) |

## Filtering rules

* Evidence codes kept: `EXP, IDA, IPI, IMP, IGI, IEP, HTP, HDA, HMP, HGI, HEP, TAS, IC`.
* The retained code list includes experimental codes as well as TAS and IC. IEA (electronic) and ND (no data) were excluded.
* Only RNAcentral entries were retained.
* Test-set construction: `(release 225 ∪ release 233) − release 219`, followed by sequence-level
  de-duplication against the training set (32 overlapping sequences removed), yielding 422 records.
* Note on counts: `219.fasta` contains 2,154 **records** (1,985 distinct sequences; 169 records
  share a sequence with another record). The paper quotes the record count.

## Sequence-level note

Identifiers follow RNAcentral (`URS…`). Training identifiers in this release may include the
taxon suffix (for example, `URS…_10090`), while test FASTA record IDs use the FASTA identifier
before the first whitespace. Preserve the exact identifiers in each FASTA/TSV pair when matching
sequences and annotations; do not strip suffixes unless the annotations are transformed too.

Licenses: UniProt-GOA and RNAcentral data are distributed under CC BY 4.0. Please cite UniProt,
RNAcentral and the Gene Ontology Consortium alongside this work.

## Source-preview audit status

The orientation-aware train/test overlap audit is ongoing. A reverse-complement exact match was reported during subsequent sequence-identity analysis; its sequence provenance and interpretation remain under review. The packaged datasets retain the original benchmark records.
