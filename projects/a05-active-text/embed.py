"""Refresh numeric data inside the reviewed report. Narrative refers to the archived run."""
from pathlib import Path
import json

root = Path(__file__).resolve().parent
page = root/'report.html'
data = (root/'results/summary.json').read_text()
html = page.read_text()
a = html.index('>',html.index('<script type="application/json" id="results"'))+1
b = html.index('</script>',a)
page.write_text(html[:a]+json.dumps(json.loads(data),separators=(',',':'))+html[b:])
