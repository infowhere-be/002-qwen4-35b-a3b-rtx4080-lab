# Sums resident RAM (Rss) per mapped .gguf file of a process: proves which part of the model sits in RAM vs stays on SSD.
/^[0-9a-f]+-[0-9a-f]+ / { f = ($NF ~ /\.gguf$/) ? $NF : "" ; next }
/^Rss:/ { if (f != "") r[f] += $2 }
/^Size:/ { if (f != "") s[f] += $2 }
END { for (k in r) printf "%-70s resident %8.0f MB of %8.0f MB mapped\n", k, r[k]/1024, s[k]/1024 }
