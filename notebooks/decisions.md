## Decisions 

#### Decisions I'm making while developing. 

### 01_eda.ipynb

- **Missing values in `news`:** I'll fill them with blanks instead of dropping rows. Missing counts in train: `abstract` 5,415 (~5.3%), `title_entities` 3, `abstract_entities` 6.
  - `abstract`: fill with `""`, and add a `has_abstract` flag first so the missingness stays visible to the model.
  - `title_entities` / `abstract_entities`: fill with `"[]"` (an empty list) instead of `""`, so JSON parsing doesn't break.
  - For each split, I'll fill blanks on a copy. 

- **Text length:** no scaling. Embeddings are a fixed size no matter how long the text is, and I'll L2-normalize them. Titles are about the same length in every category (median 7-11 words) and abstracts are short (99th percentile is 84 words).
  - Missing abstracts depend on category (0.1% of video, 10.3% of autos), so `has_abstract` partly stands in for category.
  - I'll embed title + abstract as one string, so articles with no abstract still get a useful vector from the title.
  - At eval time, I'll compare AUC/nDCG for articles with and without an abstract.
