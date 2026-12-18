import json
from remotezip import RemoteZip
ZIP_URL = "https://download.microsoft.com/download/b/8/8/b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip"

def main():
    with RemoteZip(ZIP_URL) as rz:
        video_names = [n for n in rz.namelist() if n.startswith('ASL_Citizen/videos/') and n.lower().endswith('.mp4')]
    print('found', len(video_names), 'video entries')
    # also write a simple json with mapping sign->count
    sign_counts = {}
    for name in video_names:
        filename = name.split('/')[-1]
        if '-' in filename:
            sign = filename.split('-')[1].rsplit('.mp4',1)[0].upper()
        else:
            sign = filename.rsplit('.mp4',1)[0].upper()
        sign_counts[sign] = sign_counts.get(sign, 0) + 1
    with open('C:/asl_citizen_download/video_sign_counts.json', 'w') as f:
        json.dump(sign_counts, f, indent=2)
    print('sign count json written')

if __name__ == '__main__':
    main()
