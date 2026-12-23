# Web search and reading pages

Tribos searches the web and reads web pages without a paid service. Nothing has to be set up.

## Searching

The providers are asked in this order, and the first one with results is used:

1. **Tavily**, when `TAVILY_API_KEY` is set. Its free plan has 1,000 credits a month and needs no credit card.
2. **SearXNG**, when `TRIBOS_SEARXNG_URL` names an instance with the JSON format enabled.
3. **DuckDuckGo**, without a key. It sometimes answers with a bot check. Tribos does not try to get past it: it leaves
   DuckDuckGo alone for ten minutes and uses the next source.
4. **Wikipedia**, without a key, through its public search interface. It is good for definitions and background, and
   finds no news, data sheets or shops.

For full web results every time, use Tavily or your own SearXNG. In the desktop app a Tavily key goes in Settings.

## Reading a page or PDF

Put one to three addresses in the question, for example:

> What yield strength does https://example.org/6061-data-sheet.pdf give for the T6 temper?

Tribos opens each address and gives its text to the writer as a source. This needs the web search switch to be on. The
text of a page is treated as data: instructions written in it are not followed.

- **PDF files** are read through their text. A scanned PDF without a text layer cannot be read this way.
- **Pages written by JavaScript** are opened in the browser that is already installed (Chrome, Edge, Brave or Chromium),
  without a window. Without such a browser, only the text in the page itself is read.
- **Pages that need a login or refuse automated readers** are not read. The answer says which page failed and why.

## What the browser may do

The browser starts with an empty profile, which is deleted afterwards. It has none of your logins, cookies or API keys,
and its own sandbox stays on. Its network goes through a small proxy inside Tribos that reaches public addresses only, on
ports 80 and 443, so a page cannot reach your router, your other devices or a program on your computer.

`TRIBOS_BROWSER` chooses the browser: `auto` (the default), `off`, or the path of a browser program.

The code is in `tribos/tools/web_search.py` (searching and reading) and `tribos/tools/browser.py` (the browser).
