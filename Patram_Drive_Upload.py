#@title Save the verified Patram ZIP to My Drive / SchemeSetu
from pathlib import Path
from tqdm.auto import tqdm
from google.colab import auth
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
import hashlib
import zipfile

def upload_patram(path):
    path = Path(path)
    if not path.is_file() or not zipfile.is_zipfile(path):
        raise FileNotFoundError("Finish creating the model ZIP first. Check ZIP_PATH.")
    size = path.stat().st_size
    auth.authenticate_user()
    drive_api = build("drive", "v3", cache_discovery=False)
    api = drive_api.files()
    folder_query = ("'root' in parents and trashed=false and name='SchemeSetu' "
                    "and mimeType='application/vnd.google-apps.folder'")
    folders = api.list(q=folder_query, fields="files(id)").execute(num_retries=4)["files"]
    folder_id = (folders[0] if folders else api.create(
        body={"name":"SchemeSetu", "mimeType":"application/vnd.google-apps.folder",
              "parents":["root"]}, fields="id").execute())["id"]

    def progress(title):
        return tqdm(total=size, desc=title, unit="B", unit_scale=True, unit_divisor=1024,
                    mininterval=.3, bar_format="{desc} {percentage:5.1f}% |{bar}| {n_fmt}/{total_fmt} [{elapsed} • ETA {remaining} • {rate_fmt}]")

    checksum = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as f, progress("Checking ZIP") as bar:
        for chunk in iter(lambda: f.read(8*1024**2), b""):
            checksum.update(chunk)
            bar.update(len(chunk))
    digest = checksum.hexdigest()
    fields = "id,name,size,md5Checksum,webViewLink"
    safe_name = path.name.replace("\\", "\\\\").replace("'", "\\'")
    matches = api.list(q=f"'{folder_id}' in parents and trashed=false and name='{safe_name}'",
                       fields=f"files({fields})").execute(num_retries=4)["files"]
    def verified(item):
        return int(item.get("size",-1)) == size and item.get("md5Checksum") == digest
    result = next((item for item in matches if verified(item)), None)
    if result is None:
        quota = drive_api.about().get(fields="storageQuota").execute(num_retries=4)["storageQuota"]
        if "limit" in quota and int(quota["limit"]) - int(quota.get("usage",0)) < size:
            raise RuntimeError(f"Drive needs at least {size/1024**3:.2f} GiB of free space.")
        media = MediaFileUpload(str(path), mimetype="application/zip", chunksize=32*1024**2, resumable=True)
        request = api.create(body={"name":path.name,"parents":[folder_id]}, media_body=media, fields=fields)
        try:
            with progress("Uploading to Drive") as bar:
                while result is None:
                    status, result = request.next_chunk(num_retries=5)
                    if status is not None:
                        bar.update(max(0, status.resumable_progress-bar.n))
                bar.update(size-bar.n)
        finally:
            media.stream().close()
        result = api.get(fileId=result["id"], fields=fields).execute(num_retries=4)
        if not verified(result):
            raise IOError("Drive size or checksum mismatch. Keep the local ZIP and retry.")
    else:
        print("An identical file is already in Drive. Skipping upload.")
    print(f"Verified 100% • {size/1024**3:.2f} GiB • My Drive / SchemeSetu / {path.name}")
    print(result.get("webViewLink") or "https://drive.google.com/open?id="+result["id"])

if "ZIP_PATH" not in globals():
    raise RuntimeError("Run this in the Colab session where the recovery cell created ZIP_PATH.")
upload_patram(ZIP_PATH)
