# slugger

`slugify(text)` converts a heading into a URL slug:

1. lowercase the text;
2. replace every run of characters outside `[a-z0-9]` with a single hyphen `-`;
3. remove leading and trailing hyphens;
4. return the result (possibly an empty string).
