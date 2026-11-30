# What Separates NCAA Tournament Teams From Everyone Else? (KenPom Ratings)

Individual final project for CSC 405/605/705 Data Science (Fall 2026, UNCG). Built with Python, Streamlit, scikit-learn, and LangChain with Google Gemini.

## Dataset

KenPom college basketball ratings, 2000 to 2026, one row per team per season (17 columns: tempo, offensive and defensive efficiency, adjusted efficiency margin, ranks, and tournament seed).

Source: https://betteranalyst.com/datasets/kenpom-march-madness (file: `kenpom_march_madness_2000_2026.xlsx`, needs a free account to download). No license is stated on the page, so the data file is not included in this repo. Download it yourself and put it in `data/`.

## Objective

Figure out if a team's KenPom ratings (offense, defense, tempo) can tell us whether it made the NCAA tournament, which ratings matter most, and whether a more advanced model beats a simple baseline.

What the report covers: dataset overview, missing values and outliers, group-by and descriptive stats, 8 labeled figures with interpretations, a Welch t-test plus correlations, Logistic Regression (baseline) vs Random Forest (advanced) with a year-based train/test split, AI-assisted analysis through LangChain, and conclusions.

## Repo structure

```
data/      put kenpom_march_madness_2000_2026.xlsx here (not committed)
src/
  app.py       Streamlit report
  analysis.py  cleaning, stats tests, models
  ai.py        LangChain + Gemini prompts and chains
figures/   PNGs the app saves when it runs
report/    exported PDF of the final report
requirements.txt
.env.example
```

## How to run

1. Python 3.10 or newer. Clone the repo and install packages:

   ```
   pip install -r requirements.txt
   ```

2. Download the dataset from the link above and save it as `data/kenpom_march_madness_2000_2026.xlsx`. (If the file is missing, the app lets you upload it in the sidebar. You can also set `KENPOM_PATH` to a different location.)

3. For the AI section, get a free Google AI Studio API key, copy `.env.example` to `.env`, and paste the key in. Everything except the AI buttons works without a key.

4. Start the app from the repo root:

   ```
   python -m streamlit run src/app.py
   ```

5. To get a PDF of the report, open the app in Chrome and use Print, then Save as PDF. The PDF I submitted is in `report/`.

## Notes on the data and choices

- A blank `seed` means the team did not make the tournament. I turn that into a yes/no column, `made_tournament`, instead of filling or dropping it.
- Seasons where the seed labels are incomplete are excluded, and the app says which ones and why. 2020 is not in the file at all (no tournament that year).
- AdjEM equals AdjOE minus AdjDE, so models use AdjOE, AdjDE, and AdjTempo only.
- I don't know if KenPom's ratings in this file include the tournament games, so there could be some leakage. It's listed as a limitation in the report.

## AI use

The AI section uses Gemini through LangChain (`PromptTemplate | ChatGoogleGenerativeAI | StrOutputParser`). Gemini only gets a text summary of the data. For each use, the app shows the prompt, the answer, and boxes where I wrote whether I accepted, modified, or rejected it and why.
