import subprocess
import time

print("Starting server...")
process = subprocess.Popen(["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

time.sleep(5)
if process.poll() is not None:
    print("Server crashed!")
    out, err = process.communicate()
    print("STDOUT:", out)
    print("STDERR:", err)
else:
    print("Server is running.")
    process.terminate()
