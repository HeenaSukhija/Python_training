import math
import random
from datetime import date
from pathlib import Path

print(math.sqrt(144))
print(random.randint(1,7))
print(date(2026,6,3).strftime("%d %b %Y"))


p.write_text("Hello file !", encoding="utf-8")
print(p.read_text(encoding="utf-8"))