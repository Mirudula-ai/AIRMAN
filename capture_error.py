import traceback
try:
    import app.main
    print("Success")
except Exception as e:
    with open("error2.log", "w", encoding="utf-8") as f:
        f.write(traceback.format_exc())
