"""Check organized notebook copies and the added D2/X11 source cells."""
import glob, hashlib, json, pathlib, re, sys
from collections import Counter


def fingerprint(cell):
    payload = json.dumps({"type": cell["cell_type"], "source": "".join(cell.get("source", [])),
                          "outputs": cell.get("outputs", [])}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


orig = json.load(open("VISER.ipynb", encoding="utf-8"))["cells"]
ofp = [fingerprint(c) for c in orig]
original_mark = re.compile(r"^Original cell #(\d+) in VISER\.ipynb$")
file_mark = re.compile(r"^Added file: ([A-Za-z0-9_.-]+)")
added_files = ("D2_extend_counting_test.py", "X11_dots_plus_finder.py")
seen, added_seen, problems, found_fp = Counter(), Counter(), [], []

for path in sorted(glob.glob("notebooks/*.ipynb")):
    cells = json.load(open(path, encoding="utf-8"))["cells"]
    k = 0
    while k < len(cells):
        c = cells[k]
        marker = "".join(c.get("source", [])).strip() if c["cell_type"] == "markdown" else ""
        original = original_mark.match(marker)
        added = file_mark.match(marker)
        if not original and not added:
            problems.append(f"{path}: cell {k} is not a marker and not preceded by one")
            k += 1
            continue
        if k + 1 >= len(cells):
            problems.append(f"{path}: marker at cell {k} has no following code cell")
            break
        copied = cells[k + 1]
        if copied["cell_type"] != "code":
            problems.append(f"{path}: marker at cell {k} is not followed by a code cell")
        if original:
            i = int(original.group(1))
            fp = fingerprint(copied)
            found_fp.append(fp)
            seen[i] += 1
            if i >= len(orig):
                problems.append(f"{path}: original marker #{i} does not exist in VISER.ipynb")
            elif fp != ofp[i]:
                problems.append(f"{path}: copy of original cell #{i} differs (source or outputs)")
        else:
            name = added.group(1)
            added_seen[name] += 1
            source_path = pathlib.Path(name)
            if name not in added_files:
                problems.append(f"{path}: unexpected added-file marker {name}")
            elif not source_path.exists():
                problems.append(f"{path}: added source file is missing: {name}")
            else:
                expected = source_path.read_text(encoding="utf-8").replace("\r\n", "\n")
                actual = "".join(copied.get("source", [])).replace("\r\n", "\n")
                if copied["cell_type"] != "code" or actual != expected:
                    problems.append(f"{path}: added-file cell for {name} differs from its source")
        k += 2

missing_original = [i for i in range(len(orig)) if seen[i] == 0]
duplicate_original = [i for i, count in seen.items() if count > 1 or i >= len(orig)]
missing_added = [name for name in added_files if added_seen[name] == 0]
duplicate_added = [name for name in added_files if added_seen[name] > 1]
multiset_ok = Counter(found_fp) == Counter(ofp)
found_count = sum(seen[i] > 0 for i in range(len(orig))) + sum(added_seen[name] > 0 for name in added_files)
total = len(orig) + len(added_files)
extras = [f"added file: {name}" for name in added_files]
extras.extend(f"duplicate original cell: #{i}" for i in duplicate_original)
extras.extend(f"duplicate added file: {name}" for name in duplicate_added)
print(f"total cells: {total} | found: {found_count} | missing: {len(missing_original) + len(missing_added)}")
print("extra:", extras)
print(f"original-cell fingerprints identical: {multiset_ok} | other problems: {len(problems)}")
if missing_original: print("MISSING ORIGINAL CELLS:", missing_original)
if missing_added: print("MISSING ADDED FILES:", missing_added)
for problem in problems: print("PROBLEM:", problem)

# P1b is not duplicated as a separate file cell: its exact source is original master cell #103.
p1b = pathlib.Path("P1b_lvlmcount_7b_two_step.py")
if p1b.exists() and "".join(orig[103].get("source", [])) .rstrip("\n") == p1b.read_text(encoding="utf-8").rstrip("\n"):
    print("P1b source represented by original cell #103: PASS")
else:
    problems.append("P1b source is not represented by original cell #103")

sys.exit(0 if not (missing_original or duplicate_original or missing_added or duplicate_added or problems) and multiset_ok else 1)
