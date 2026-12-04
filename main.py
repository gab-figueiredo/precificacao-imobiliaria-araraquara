"""Interface de Linha de Comando (CLI) para o Pipeline de Precificação Imobiliária.

Projeto Integrador IV - UNIVESP (Araraquara/SP).
"""

import argparse
import logging
import sys

from src.modeling.predict import PropertyPricePredictor
from src.pipeline import (
    run_clustering,
    run_deduplication,
    run_evaluation,
    run_extraction,
    run_full_pipeline,
    run_processing,
    run_training,
)


# Configuração de Logging Global
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Pipeline Preditivo do Mercado Imobiliário de Araraquara/SP - UNIVESP PI-IV",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    subparsers = parser.add_subparsers(dest="command", help="Comandos disponíveis")

    # Comando: extract
    parser_extract = subparsers.add_parser("extract", help="Extrai dados brutos via API MicroSys CRM")
    parser_extract.add_argument(
        "--agency",
        choices=["borsari", "teddework", "saopaulo", "all"],
        default="all",
        help="Imobiliária a ser extraída (default: all)",
    )
    parser_extract.add_argument(
        "--force",
        action="store_true",
        help="Força nova extração via rede mesmo se o arquivo bruto já existir",
    )

    # Comando: process
    parser_process = subparsers.add_parser("process", help="Normaliza os dados brutos para o schema canônico")
    parser_process.add_argument(
        "--agency",
        choices=["borsari", "teddework", "saopaulo", "all"],
        default="all",
        help="Imobiliária a ser processada (default: all)",
    )

    # Comando: deduplicate
    subparsers.add_parser(
        "deduplicate",
        help="Executa o motor de desduplicação espacial e gera a base canônica analítica",
    )

    # Comando: cluster
    subparsers.add_parser(
        "cluster",
        help="Executa o modelo K-Means para segmentação em submercados espaciais e gera base analítica",
    )

    # Comando: train

    subparsers.add_parser(
        "train",
        help="Treina, valida via 5-Fold CV e seleciona o melhor modelo preditivo",
    )

    # Comando: evaluate
    subparsers.add_parser(
        "evaluate",
        help="Calcula métricas detalhadas no conjunto de teste holdout",
    )

    # Comando: predict
    parser_predict = subparsers.add_parser("predict", help="Estima o valor de mercado de um imóvel específico")
    parser_predict.add_argument("--tipo", type=str, default="Apartamentos", help="Tipo (Casas ou Apartamentos)")
    parser_predict.add_argument("--subtipo", type=str, default="Padrão", help="Subtipo do imóvel")
    parser_predict.add_argument("--bairro", type=str, required=True, help="Nome do bairro em Araraquara")
    parser_predict.add_argument("--area", type=float, required=True, help="Área útil/construída em m²")
    parser_predict.add_argument("--quartos", type=float, default=2.0, help="Número de quartos/dormitórios")
    parser_predict.add_argument("--banheiros", type=float, default=1.0, help="Número de banheiros")
    parser_predict.add_argument("--garagens", type=float, default=1.0, help="Vagas de garagem")
    parser_predict.add_argument("--condominio", type=float, default=0.0, help="Valor do condomínio mensal (R$)")
    parser_predict.add_argument("--iptu", type=float, default=0.0, help="Valor do IPTU mensal (R$)")

    # Comando: run-all
    parser_all = subparsers.add_parser(
        "run-all",
        help="Executa a esteira completa ponta a ponta (extract -> process -> deduplicate -> train -> evaluate)",
    )
    parser_all.add_argument(
        "--force-extract",
        action="store_true",
        help="Força re-extração via web dos dados de todas as imobiliárias",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if not args.command:
        logger.info("Nenhum comando especificado. Executando o pipeline completo padrão (run-all)...")
        run_full_pipeline(force_reload_extraction=False)
        return

    if args.command == "extract":
        run_extraction(agency_key=args.agency, force_reload=args.force)

    elif args.command == "process":
        run_processing(agency_key=args.agency)

    elif args.command == "deduplicate":
        run_deduplication()

    elif args.command == "cluster":
        run_clustering()

    elif args.command == "train":

        run_training()

    elif args.command == "evaluate":
        run_evaluation()

    elif args.command == "predict":
        predictor = PropertyPricePredictor()
        result = predictor.predict(
            tipo=args.tipo,
            area_m2=args.area,
            bairro=args.bairro,
            quartos=args.quartos,
            banheiros=args.banheiros,
            garagens=args.garagens,
            subtipo=args.subtipo,
            valor_condominio=args.condominio,
            valor_iptu=args.iptu,
        )

        print("\n" + "=" * 55)
        print("      ESTIMATIVA DE PREÇO PREDITIVO DE MERCADO")
        print("=" * 55)
        print(f" Imóvel: {args.tipo} ({args.subtipo}) - {args.bairro}")
        print(f" Metragem: {args.area:.1f} m² | {int(args.quartos)} quartos | {int(args.banheiros)} banheiros | {int(args.garagens)} vagas")
        print("-" * 55)
        print(f" VALOR ESTIMADO: R$ {result['preco_estimado']:,.2f}")
        print(f" Faixa Sugerida: R$ {result['faixa_min_mercado']:,.2f} até R$ {result['faixa_max_mercado']:,.2f}")
        print(f" Preço / m²:     R$ {result['preco_m2_estimado']:,.2f} / m²")
        print("=" * 55 + "\n")

    elif args.command == "run-all":
        run_full_pipeline(force_reload_extraction=args.force_extract)


if __name__ == "__main__":
    main()
