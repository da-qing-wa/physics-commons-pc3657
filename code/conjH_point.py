import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))
import test_conjecture_H as T
print(json.dumps(T.run(float(sys.argv[1]), int(sys.argv[2]))))
