#!/usr/bin/env bash
export LC_NUMERIC="en_US.UTF-8"

set -euo pipefail

usage() {
	cat <<'EOF'
Usage: run_part2.sh -d <dataset> -sw <stopwords> -o <output> [-c]
	-d   Location of the dataset
	-sw  Location of the stopwords file
	-o   Output directory
	-c   Use cluster mode (spark-submit)
EOF
}

dataset=""
stopwords=""
output=""
cluster=""

while [[ $# -gt 0 ]]; do
	case "$1" in
		-d)
			dataset="$2"
			shift 2
			;;
		-sw)
			stopwords="$2"
			shift 2
			;;
		-o)
			output="$2"
			shift 2
			;;
		-c|--cluster)
			cluster="true"
			shift
			;;
		-h|--help)
			usage
			exit 0
			;;
		*)
			echo "Unknown argument: $1" >&2
			usage
			exit 1
			;;
	esac
done

if [[ -z "$dataset" || -z "$stopwords" || -z "$output" ]]; then
	echo "Missing required arguments." >&2
	usage
	exit 1
fi

start_ns=$(date +%s%N)

if [[ -n "$cluster" ]]; then
	spark-submit src/part2.py -d "$dataset" -sw "$stopwords" -o "$output"
else
	python src/part2.py -d "$dataset" -sw "$stopwords" -o "$output"
fi

end_ns=$(date +%s%N)
elapsed_ms=$(( (end_ns - start_ns) / 1000000 ))
printf 'Execution time: %.3f seconds\n' "$(awk "BEGIN {print ${elapsed_ms}/1000}")"