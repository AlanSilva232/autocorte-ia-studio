from __future__ import annotations

import argparse
import sys

from rich.console import Console

from src.pipeline import run_auto_niche_pipeline, run_url_pipeline
from src.profiles import list_profiles
from src.scheduler import run_weekly_batch


console = Console()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="AutoCorte IA Studio — Cortes 9:16 automáticos por nicho (TikTok / Shorts / Kwai)"
    )
    parser.add_argument("--profile", "-p", default=None, help="ID do perfil/canal (ex: podcasts_br)")
    parser.add_argument("--url", "-u", default=None, help="URL específica do YouTube (opcional; sem URL usa o modo automático por nicho)")
    parser.add_argument("--clips", "-n", type=int, default=1, help="Quantidade de cortes a gerar (padrão: 1)")
    parser.add_argument("--batch-week", action="store_true", help="Gera e agenda lote semanal automático pelo nicho")
    parser.add_argument("--days", type=int, default=7, help="Dias para o lote semanal (padrão: 7)")
    parser.add_argument("--times", default=None, help="Horários diários separados por vírgula (ex: 12:00,19:00)")
    parser.add_argument("--list-profiles", action="store_true", help="Lista todos os perfis/canais configurados")
    args = parser.parse_args()

    if args.list_profiles:
        for prof in list_profiles():
            console.print(f"- [bold]{prof.id}[/bold] ({prof.emoji} {prof.name} | nicho: {prof.niche_key})")
        return 0

    def emit(msg: str) -> None:
        console.print(msg)

    try:
        if args.batch_week:
            times = [t.strip() for t in args.times.split(",") if t.strip()] if args.times else None
            res = run_weekly_batch(
                profile_id=args.profile,
                days=args.days,
                daily_times=times,
                log=emit,
            )
            console.print(f"[bold green]✅ Lote concluído: {res['scheduled_count']} cortes agendados![/bold green]")
            return 0

        if args.url:
            clips = run_url_pipeline(
                youtube_url=args.url,
                profile_id=args.profile,
                num_clips=args.clips,
                log=emit,
            )
        else:
            clips = run_auto_niche_pipeline(
                profile_id=args.profile,
                num_clips=args.clips,
                log=emit,
            )

        for clip in clips:
            console.print(f"[bold green]🎬 Pronto:[/bold green] {clip.video_path}")
        return 0
    except Exception as exc:
        console.print(f"[bold red]❌ Erro:[/bold red] {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
