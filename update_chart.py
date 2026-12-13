import os
import json
import math
from datetime import datetime, timedelta, timezone
from googleapiclient.discovery import build
from google import genai
from pydantic import BaseModel

YOUTUBE_API_KEY = os.environ["YOUTUBE_API_KEY"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]

youtube = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)
ai_client = genai.Client(api_key=GEMINI_API_KEY)

SEARCH_QUERIES = [
    "버스킹 커버",
    "홍대 버스킹",
    "한강 버스킹",
    "노래 커버 cover",
    "인디 발라드 커버",
    "거리노래방 레전드"
]

class SongMetadata(BaseModel):
    is_valid_song: bool
    title: str
    artist: str
    tags: list[str]
    is_seasonal: bool
    is_melon_popular: bool
    note: str

def get_current_season_kr(month: int) -> str:
    if 3 <= month <= 5:
        return "봄 (3~5월)"
    elif 6 <= month <= 8:
        return "여름 (6~8월)"
    elif 9 <= month <= 11:
        return "가을 (9~11월)"
    return "겨울 (12~2월)"

def fetch_youtube_videos():
    now = datetime.now(timezone.utc)
    published_after = (now - timedelta(days=90)).isoformat()
    video_map = {}

    for query in SEARCH_QUERIES:
        req = youtube.search().list(
            q=query,
            part="snippet",
            type="video",
            order="viewCount",
            publishedAfter=published_after,
            maxResults=35,
            regionCode="KR"
        )
        res = req.execute()
        for item in res.get("items", []):
            vid = item["id"]["videoId"]
            if vid not in video_map:
                video_map[vid] = {
                    "video_id": vid,
                    "raw_title": item["snippet"]["title"],
                    "channel_id": item["snippet"]["channelId"],
                    "published_at": item["snippet"]["publishedAt"]
                }

    video_ids = list(video_map.keys())
    for i in range(0, len(video_ids), 50):
        chunk = video_ids[i:i+50]
        v_res = youtube.videos().list(part="statistics", id=",".join(chunk)).execute()
        for item in v_res.get("items", []):
            vid = item["id"]
            views = int(item["statistics"].get("viewCount", 0))
            video_map[vid]["views"] = views

    channel_ids = list({v["channel_id"] for v in video_map.values()})
    channel_subs = {}
    for i in range(0, len(channel_ids), 50):
        chunk = channel_ids[i:i+50]
        c_res = youtube.channels().list(part="statistics", id=",".join(chunk)).execute()
        for item in c_res.get("items", []):
            cid = item["id"]
            subs = int(item["statistics"].get("subscriberCount", 0))
            channel_subs[cid] = subs

    for v in video_map.values():
        v["subs"] = channel_subs.get(v["channel_id"], 0)

    return [v for v in video_map.values() if v.get("views", 0) >= 5000]

def analyze_song_with_ai(raw_title: str, current_season: str) -> SongMetadata:
    prompt = f"""
    유튜브 영상 제목: "{raw_title}"
    현재 계절: {current_season}

    위 유튜브 영상이 노래 커버(Cover) 또는 버스킹 라이브 영상인지 판별하고,
    1) 표준화된 '곡 제목'과 '원곡 가수명'을 추출하세요. (메들리/광고/브이로그/토크 영상이면 is_valid_song=false)
    2) tags는 반드시 다음 중 해당하는 것만 고르세요: ["남자 솔로", "여자 솔로", "아이돌 · 그룹", "밴드 · 어쿠스틱", "듀엣 · 팀 합창"]
    3) is_seasonal: 현재 계절({current_season})과 어울리는 시즌 대표곡이면 true
    4) is_melon_popular: 최근 1년 내 한국 멜론(Melon) 차트 상위권 및 노래방/스트리밍 인기곡이면 true
    5) note: 버스킹/커버 선곡 특징 한 줄 요약 (한국어 35자 이내)
    """
    response = ai_client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": SongMetadata,
        },
    )
    return SongMetadata.model_validate_json(response.text)

def main():
    now_kst = datetime.now(timezone(timedelta(hours=9)))
    current_season = get_current_season_kr(now_kst.month)
    videos = fetch_youtube_videos()

    song_groups = {}
    for v in videos:
        try:
            meta = analyze_song_with_ai(v["raw_title"], current_season)
            if not meta.is_valid_song or not meta.title or not meta.artist:
                continue

            key = f"{meta.title.strip().lower()}__{meta.artist.strip().lower()}"
            pub_date = datetime.fromisoformat(v["published_at"].replace("Z", "+00:00"))
            days_ago = (datetime.now(timezone.utc) - pub_date).days

            base_score = math.log10(max(v["views"], 10)) * 100 + (v["views"] / 5000)
            recency_mult = 1.2 if days_ago <= 90 else 1.0
            sub_mult = 1.3 if v["subs"] >= 100000 else 1.0
            video_score = base_score * recency_mult * sub_mult

            if key not in song_groups:
                song_groups[key] = {
                    "title": meta.title.strip(),
                    "artist": meta.artist.strip(),
                    "tags": meta.tags or ["남자 솔로"],
                    "is_seasonal": meta.is_seasonal,
                    "is_melon_popular": meta.is_melon_popular,
                    "note": meta.note,
                    "channels": set(),
                    "has_recent": False,
                    "has_big_channel": False,
                    "raw_score_sum": 0.0
                }

            g = song_groups[key]
            g["channels"].add(v["channel_id"])
            g["raw_score_sum"] += video_score
            if recency_mult > 1.0:
                g["has_recent"] = True
            if sub_mult > 1.0:
                g["has_big_channel"] = True
        except Exception as e:
            print(f"Skip video {v['raw_title']}: {e}")

    ranked_list = []
    for g in song_groups.values():
        multi_mult = 1.5 if len(g["channels"]) >= 2 else 1.0
        season_mult = 1.1 if g["is_seasonal"] else 1.0
        melon_mult = 1.1 if g["is_melon_popular"] else 1.0

        total_mult = (1.2 if g["has_recent"] else 1.0) * \
                     (1.3 if g["has_big_channel"] else 1.0) * \
                     multi_mult * season_mult * melon_mult

        final_score = g["raw_score_sum"] * multi_mult * season_mult * melon_mult

        tags = list(g["tags"])
        if g["is_seasonal"] and "계절 특화" not in tags:
            tags.append("계절 특화")

        badges = []
        if g["has_recent"]: badges.append("최근(1.2x)")
        if g["has_big_channel"]: badges.append("대형(1.3x)")
        if multi_mult > 1.0: badges.append("다수(1.5x)")
        if season_mult > 1.0: badges.append("계절(1.1x)")
        if melon_mult > 1.0: badges.append("멜론(1.1x)")

        ranked_list.append({
            "title": g["title"],
            "artist": g["artist"],
            "tags": tags,
            "mult": f"{total_mult:.2f}x",
            "badges": badges,
            "note": g["note"],
            "final_score": final_score
        })

    ranked_list.sort(key=lambda x: x["final_score"], reverse=True)
    top_50 = []
    for idx, item in enumerate(ranked_list[:50], start=1):
        del item["final_score"]
        item["rank"] = idx
        top_50.append(item)

    output = {
        "updated_at": now_kst.strftime("%Y-%m-%d %H:%M KST"),
        "season": current_season,
        "songs": top_50
    }

    with open("ranking.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"Successfully updated TOP {len(top_50)} chart at {output['updated_at']}")

if __name__ == "__main__":
    main()
