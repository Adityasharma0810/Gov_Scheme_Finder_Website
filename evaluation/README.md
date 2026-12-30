# SchemeSetu evaluation for Track 4

[Two-page report](track4-report.pdf) · [All 30 pages in one PDF](briefs.pdf) · [Individual PDFs](documents/) · [Question-level results](results.csv) · [Measurements and cost assumptions](measurements.json)

A farmer needs a specific answer about paperwork, money or the application process. We tested whether Patram could find **one requested fact in each of 30 different scheme records**. For example, [brief 15](documents/15-595.pdf) lists two allowances. Patram quoted ₹37,500 per hectare for cultivation and kept the ₹5,000 allowance separate.

## What the reader saw

We selected 30 records about agriculture, fisheries and related programmes from the [project catalogue](../data/schemes.json). Each one-page English PDF contains the scheme name and the passages the [app selected](../scheme-assistant.js) for that question. These are project-generated excerpts. They preserve the catalogue wording, occasional errors and truncations. They are not scans or original government notifications.

The [original 30-page file](briefs.pdf) supplied the pages for the first run. We split it into 30 standalone PDFs for the second run and checked the extracted text against both the original and the app. File names pair the page number with the zero-based catalogue ID. We used the **same 30 questions twice**, so this is one set of 30 documents.

## Accuracy by field

| Questions | Cases | Patram alone | SchemeSetu after the unit check |
| --- | ---: | ---: | ---: |
| Required documents | 10 | 10/10 | 10/10 |
| Benefit amounts or terms | 10 | 9/10 | 10/10 |
| Application steps | 10 | 10/10 | 10/10 |
| **All fields** | **30** | **29/30 (96.7%)** | **30/30 (100%)** |

Both runs produced identical raw answers. On [brief 12](documents/12-461.pdf), Patram returned “2.00”. The question specified crore rupees and the passage confirmed that unit. The app restored “crore” when we replayed the saved answers. This was the only change. [Inspect each question, scoring pattern, raw answer and displayed answer](scheme-checks.json).

We reused these questions after revising the benefits prompt. Each case checks for a predefined fact using a case-insensitive regular expression. A match does not establish that every claim in the answer is correct. These development checks do not measure performance on unseen documents, search ranking, OCR, translation or eligibility decisions. No fine-tuning used these examples.

## Speed on the laptop

The [3-bit HQQ reader](../patram_runtime.py) used an NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM), 24 GB system RAM and custom CUDA kernels. It ran all 32 decoder blocks on the GPU and kept vocabulary tables in system RAM. Each run used a single warm-up question, then batch size one.

| Input | Total time | Pages/min | Median | 95th percentile | Peak GPU tensors |
| --- | ---: | ---: | ---: | ---: | ---: |
| [One file, 30 pages](scheme-checks.json) | 123.03 s | 14.63 | 3.51 s | 8.52 s | 3,440 MiB |
| [30 separate files](energy-run.json) | 78.52 s | 22.92 | 2.25 s | 5.52 s | 3,440 MiB |

The first row is the measurement in the presentation. The second is the additional run with GPU energy logging. Each is a single observation under local conditions. The difference cannot be attributed to file layout alone.

We divided 1,800 by total seconds for pages per minute. Each response includes PDF text extraction, prompt assembly, Patram generation and GPU synchronisation. The first run opened the combined PDF inside the total timer. The second opened each PDF inside its response timer. The 95th percentile is the 29th sorted time. PyTorch reports peak allocated GPU tensor memory. Both runs exclude model loading, document preparation, catalogue lookup, translation, browser and network latency, and the subsequent answer check.

## Two cost questions

**What did the GPU use while reading?** The [NVIDIA energy counter](energy-run.json) rose from 32,373,986 to 36,462,972 millijoules during the separate-file run. This gives 4,088,986 ÷ 3,600,000 = **1.1358 Wh over 30 pages**. At an assumed ₹10/kWh, the scaled GPU electricity estimate is **₹0.38 per 1,000 pages**. This covers the whole GPU during that interval, including background work. It excludes CPU, RAM, display, startup and idle time outside the run. We did not measure power at the wall.

**What would a shared laptop cost to operate?** A ₹60,000 laptop over 3 years at 250 working days per year costs ₹80 per day. Assuming 100 W for the entire laptop over 8 hours at ₹10/kWh adds ₹8 per day. Divide ₹88 by daily volume and multiply by 1,000. This scenario already includes electricity. Do not add the GPU figure again.

| Pages per working day | Hardware and power per page | Hardware and power per 1,000 pages |
| ---: | ---: | ---: |
| 10 | ₹8.80 | ₹8,800 |
| **50** | **₹1.76** | **₹1,760** |
| 100 | ₹0.88 | ₹880 |

The scenario assumes one question per page. It excludes labour, maintenance, connectivity, speech, translation and hosting. These estimates are not user fees.

## Document index

Open a number to read the exact input. The times below are for the separate-file run. The [CSV](results.csv) includes both runs, the expected fact, the complete model answer, the app answer and the scoring rule.

### Required documents

| PDF | Question | Expected fact | Patram | App | Time |
| --- | --- | --- | --- | --- | ---: |
| [01](documents/01-2302.pdf) | I have Aadhaar and my photo. What other document is missing? | Milk Producer Society Membership Receipt | Pass | Pass | 1.97 s |
| [02](documents/02-406.pdf) | Which two numbered land certificates appear in the document list? | 7/12 and 8-A | Pass | Pass | 2.65 s |
| [03](documents/03-99.pdf) | Which document is specifically listed for disabled applicants? | Disability certificate | Pass | Pass | 3.76 s |
| [04](documents/04-2475.pdf) | Which document proves a tenant's right to use the land? | Proof of lease | Pass | Pass | 1.84 s |
| [05](documents/05-831.pdf) | How old can my Jamabandi copy be according to the document list? | Six months | Pass | Pass | 0.85 s |
| [06](documents/06-752.pdf) | Which identity document must a landowner submit if issued? | Farmer identity card | Pass | Pass | 6.15 s |
| [07](documents/07-494.pdf) | Which caste document is listed? | Scheduled Caste certificate | Pass | Pass | 1.21 s |
| [08](documents/08-2474.pdf) | What purchase document is listed for a tractor? | Tractor purchase invoice or quotation | Pass | Pass | 1.93 s |
| [09](documents/09-329.pdf) | Which birth-related document is listed? | Birth certificate | Pass | Pass | 0.82 s |
| [10](documents/10-302.pdf) | What land record is listed as proof of ownership? | 8-A land record | Pass | Pass | 1.45 s |

### Benefit amounts and terms

| PDF | Question | Expected fact | Patram | App | Time |
| --- | --- | --- | --- | --- | ---: |
| [11](documents/11-2687.pdf) | What processing fee in rupees applies to the 5 HP pump? | 4800 | Pass | Pass | 1.74 s |
| [12](documents/12-461.pdf) | What is the maximum subsidy in crore rupees? | 2 crore | Unit missing | Pass | 1.32 s |
| [13](documents/13-3389.pdf) | What subsidy percentage applies to buying farming items? | 50% | Pass | Pass | 0.93 s |
| [14](documents/14-1092.pdf) | What is the benefit for someone declared lost at sea? | 200000 rupees | Pass | Pass | 2.39 s |
| [15](documents/15-595.pdf) | What is the financial benefit per hectare for coconut cultivation? | 37500 rupees | Pass | Pass | 2.40 s |
| [16](documents/16-3374.pdf) | What is the minimum borewell yield in GPH under this benefit? | 1000 GPH | Pass | Pass | 1.36 s |
| [17](documents/17-3070.pdf) | What is the maximum subsidy in rupees for birds and feed? | 4500 rupees | Pass | Pass | 1.47 s |
| [18](documents/18-2465.pdf) | What is the maximum loan amount to buy a fishing boat? | 60000 rupees | Pass | Pass | 3.70 s |
| [19](documents/19-2493.pdf) | What subsidy amount is available per quintal? | 1000 rupees | Pass | Pass | 2.46 s |
| [20](documents/20-1914.pdf) | What is the benefit per hectare for a millet demonstration? | 6000 rupees | Pass | Pass | 2.12 s |

### Application steps

| PDF | Question | Expected fact | Patram | App | Time |
| --- | --- | --- | --- | --- | ---: |
| [21](documents/21-700.pdf) | Where do I submit my signed application? | Horticulture Development Officer | Pass | Pass | 5.43 s |
| [22](documents/22-252.pdf) | Which officer should I contact first to apply? | District Animal Husbandry and Veterinary Officer | Pass | Pass | 3.41 s |
| [23](documents/23-1787.pdf) | What selection rule does the application process use? | First come first served | Pass | Pass | 3.38 s |
| [24](documents/24-1647.pdf) | Where do I get a hard copy of the application form? | District Social Welfare Office | Pass | Pass | 1.38 s |
| [25](documents/25-1484.pdf) | Where do I collect the application form? | Agricultural Office | Pass | Pass | 2.69 s |
| [26](documents/26-3196.pdf) | Which portal should I use to apply online? | i-Khedut | Pass | Pass | 4.58 s |
| [27](documents/27-556.pdf) | Who provides the recommendations for my application? | Panchayat Leaders | Pass | Pass | 5.52 s |
| [28](documents/28-2473.pdf) | Who at the bank provides the application form? | Secretary or Special Officer | Pass | Pass | 4.51 s |
| [29](documents/29-1479.pdf) | Which committee receives the completed application? | Secured Deposit Determination Committee | Pass | Pass | 2.05 s |
| [30](documents/30-1512.pdf) | Through which district official should the society submit its proposal? | District Registrar | Pass | Pass | 3.02 s |

## Public benchmark and quantisation

In a separate run, the 3-bit reader matched **43/50 (86%)** reference answers exactly after normalisation and averaged **90.33% token F1** on a random sample of [SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/) development questions. This tests English passage reading. It gives no estimate of scanned-form accuracy. The [sample scores](squad-sample.csv) include question IDs and predictions. We sampled without replacement in dataset order using Python's random.Random(42). For each question we took the best normalised exact match and token F1 across reference answers. We lowercased, removed ASCII punctuation and English articles, and collapsed whitespace. SQuAD data by Rajpurkar and colleagues and the derived sample are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

The [Tesla T4 comparison](../Patram_Evaluation.html) used a different task with eight rendered document questions per HQQ setting. Both 4-bit and 3-bit passed 8/8. Both 2-bit and 1-bit passed 0/8. The 3-bit run used 622 MiB less peak GPU memory than 4-bit and took 3.54 seconds longer at the median. There was no full-precision baseline. The laptop measurements above use extracted text.

## Verify or repeat

From the repository root, run the following with Node.js and Python 3.12. The checks require no model, API key or GPU.

```sh
npm ci
node --test evaluation.test.js
python -m pip install pypdf==6.21.4
python evaluation/measure.py
```

The Node tests replay stored outputs through the app and recalculate the published measurements. The Python check compares all 30 individual documents with the original pages and the [current app prompts](prompts.mjs). It normalises whitespace and checks that the expected fact appears in each input.

To repeat the individual-file run, follow the [local model setup](../README.md#fresh-installation), close any other model worker and use that same Python environment. Choose a new output path for each run. On one NVIDIA GPU with a supported energy counter, run the following.

```sh
python -m pip install pypdf==6.21.4 nvidia-ml-py==13.580.82
python evaluation/measure.py --run my-run.json --energy
```

Omit `--energy` to time the model without NVML. The script passes the extracted page, question and app instructions to Patram. It does not pass the reference answers or matching rules. Results can vary with the device, software and other processes. The [saved energy run](energy-run.json) records the driver and package versions.
