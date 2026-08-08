import os
import glob
import re


# ============================================================
# Settings
# ============================================================

OUTPUT_FILE = "orbit_statistics.txt"

# Filename patterns
REGULAR_PATTERN = "200x200/regular_orbit_table_B=*.txt"
CHAOTIC_PATTERN = "200x200/chaotic_orbit_table_B=*.txt"


# ============================================================
# Count ICs in a file
# ============================================================

def count_ics(filename):
    """
    Count the number of ICs (data rows) in an orbit table.

    A valid data row contains 5 numerical values:
        x, y, px, py, log10(MLE)
    """

    count = 0

    with open(filename, "r") as file:
        for line in file:

            # Split the line into columns
            parts = line.split()

            # An IC row should contain 5 values
            if len(parts) != 5:
                continue

            try:
                # Check that all five entries are numerical
                [float(value) for value in parts]

                count += 1

            except ValueError:
                # Ignore headers or other non-numerical lines
                continue

    return count


# ============================================================
# Extract B from filename
# ============================================================

def get_B_value(filename):
    """
    Extract B from filenames such as:

        regular_orbit_table_B=0.1.txt
        chaotic_orbit_table_B=0.25.txt
    """

    basename = os.path.basename(filename)

    match = re.search(r"_B=([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)\.txt$", basename)

    if match:
        return float(match.group(1))

    return None


# ============================================================
# Find files
# ============================================================

regular_files = glob.glob(REGULAR_PATTERN)
chaotic_files = glob.glob(CHAOTIC_PATTERN)


# ============================================================
# Store counts indexed by B
# ============================================================

regular_counts = {}
chaotic_counts = {}


for filename in regular_files:

    B = get_B_value(filename)

    if B is not None:
        regular_counts[B] = count_ics(filename)


for filename in chaotic_files:

    B = get_B_value(filename)

    if B is not None:
        chaotic_counts[B] = count_ics(filename)


# ============================================================
# Find all B values
# ============================================================

B_values = sorted(set(regular_counts.keys()) | set(chaotic_counts.keys()))


# ============================================================
# Write results
# ============================================================

with open(OUTPUT_FILE, "w") as output:

    output.write(
        "B              Regular ICs      Chaotic ICs      "
        "Total ICs       % Chaotic\n"
    )

    output.write("-" * 80 + "\n")

    for B in B_values:

        # If a file is missing, assume zero ICs
        regular = regular_counts.get(B, 0)
        chaotic = chaotic_counts.get(B, 0)

        total = regular + chaotic

        if total > 0:
            chaotic_percentage = 100.0 * chaotic / total
        else:
            chaotic_percentage = 0.0

        output.write(
            f"{B:<14g}"
            f"{regular:<17d}"
            f"{chaotic:<17d}"
            f"{total:<16d}"
            f"{chaotic_percentage:.6f}\n"
        )


# ============================================================
# Print results to terminal
# ============================================================

print("\nOrbit statistics")
print("=" * 80)

print(
    f"{'B':<14}"
    f"{'Regular':<17}"
    f"{'Chaotic':<17}"
    f"{'Total':<16}"
    f"{'% Chaotic':<12}"
)

print("-" * 80)

for B in B_values:

    regular = regular_counts.get(B, 0)
    chaotic = chaotic_counts.get(B, 0)

    total = regular + chaotic

    if total > 0:
        chaotic_percentage = 100.0 * chaotic / total
    else:
        chaotic_percentage = 0.0

    print(
        f"{B:<14g}"
        f"{regular:<17d}"
        f"{chaotic:<17d}"
        f"{total:<16d}"
        f"{chaotic_percentage:.6f}"
    )

print("\nResults saved to:", OUTPUT_FILE)