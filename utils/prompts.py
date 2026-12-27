"""Caption tables: one record per line, tab-separated fields.

A training sample is a row of the table.  Its identifier ``r<row index>`` alone seeds its start noise, so a row is the
same (prompt, noise) pair in the basis fit and in the corpus, whatever computes it and in whatever order.
"""
import hashlib
import unicodedata


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_prompt(prompt):
    """NFKC, single spaces, case-folded: finds duplicates, and seeds the noise of the held-out evaluation prompts."""
    return " ".join(unicodedata.normalize("NFKC", prompt).split()).casefold()


def prompt_group(prompt):
    """Identifier that all rows with the same normalised prompt share."""
    return sha256_text(normalize_prompt(prompt))


def sample_id(row_index):
    return f"r{row_index:08d}"


def is_number(text):
    try:
        float(text)
        return True
    except ValueError:
        return False


def read_prompts(path, table):
    """[(row index, prompt)] of the valid rows.  ``table`` describes the columns, see configs/prompts/."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for index, line in enumerate(f):
            fields = line.strip().split("\t")
            if (len(fields) >= table.min_fields and fields[table.column]
                    and (table.number_column is None or is_number(fields[table.number_column]))):
                rows.append((index, fields[table.column]))
    return rows


def noise_seed(tag, seed, sample):
    digest = hashlib.sha256(f"{tag}|{seed}|{sample}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def hash_ranked(keys, namespace, seed):
    """The keys in a pseudo-random order that depends on nothing but the arguments."""
    return sorted(keys, key=lambda k: hashlib.sha256(f"{namespace}|{seed}|{k}".encode("utf-8")).digest())
