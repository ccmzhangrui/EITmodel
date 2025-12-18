import os
import numpy as np
import torch
import pandas as pd
import argparse
from openpyxl import load_workbook
from openpyxl.styles import PatternFill
from deploy import EITAnalyzer


def apply_excel_color(excel_path):
    """
    Apply color formatting to the Excel summary file:
    - Grade column: specific colors for grades 0-3
    - Low confidence rows: grey background
    - Zone columns: green gradient based on percentage values
    """
    wb = load_workbook(excel_path)
    ws = wb["EIT Analysis"]

    # Color mapping for grades
    grade_colors = {
        0: "00FF00",  # Green
        1: "FFFF00",  # Yellow
        2: "FFA500",  # Orange
        3: "FF0000"  # Red
    }

    low_conf_fill = PatternFill(start_color="D3D3D3",
                                end_color="D3D3D3",
                                fill_type="solid")
    # Find column indexes by header names
    headers = {cell.value: idx + 1 for idx, cell in enumerate(ws[1])}
    grade_col = headers.get("grade")
    low_flag_col = headers.get("low_confidence_flag")
    zone_cols = [headers.get(f"ZONE{i}") for i in range(1, 5)]

    # Apply grade color formatting
    for row in range(2, ws.max_row + 1):
        grade_val = ws.cell(row=row, column=grade_col).value
        if grade_val in grade_colors:
            grade_fill = PatternFill(start_color=grade_colors[grade_val],
                                     end_color=grade_colors[grade_val],
                                     fill_type="solid")
        ws.cell(row=row, column=grade_col).fill = grade_fill
        # Apply low confidence background
        if ws.cell(row=row, column=low_flag_col).value:
            for col in range(1, ws.max_column + 1):
                ws.cell(row=row, column=col).fill = low_conf_fill

    # Apply green gradient for zone percentages
    for col in zone_cols:
        if col is None:
            continue

        values = []
        for r in range(2, ws.max_row + 1):
            val = ws.cell(row=r, column=col).value
            if val is not None:
                values.append(float(val))

        if not values:
            continue

        min_val = min(values)
        max_val = max(values)
        range_val = max_val - min_val if max_val > min_val else 1

        for r in range(2, ws.max_row + 1):
            val = ws.cell(row=r, column=col).value
            if val is None:
                continue

        intensity = int(200 - ((float(val) - min_val) / range_val) * 200)
        intensity = max(0, min(200, intensity))
        hex_color = f"00{intensity:02X}00"

        zone_fill = PatternFill(start_color=hex_color,
                                end_color=hex_color,
                                fill_type="solid")
        ws.cell(row=r, column=col).fill = zone_fill

        wb.save(excel_path)
        print(f"Excel formatting applied: {excel_path}")

    def batch_analyze(data_dir, model_path, output_dir, device="cpu", export_excel=False):
        """
        Batch process EIT data for multiple patients.
        """
        os.makedirs(output_dir, exist_ok=True)
        analyzer = EITAnalyzer(model_path, device=device)
        summary_data = []
        patient_dirs = [d for d in os.listdir(data_dir)
                        if os.path.isdir(os.path.join(data_dir, d))]
        print(f"Found {len(patient_dirs)} patient directories")

        for pid in patient_dirs:
            eit_path = os.path.join(data_dir, pid, "eit.npy")
            if not os.path.exists(eit_path):
                print(f"Skipping {pid}: eit.npy not found")
                continue

            try:
                print(f"Processing {pid}...")
                eit_array = np.load(eit_path)
                eit_tensor = torch.tensor(eit_array, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

                png_out = os.path.join(output_dir, f"{pid}_gradcam.png")
                json_out = os.path.join(output_dir, f"{pid}_gradcam.json")

                result = analyzer.analyze_eit(eit_tensor,
                                              save_heatmap_path=png_out,
                                              save_json_path=json_out)

                row = {
                    "patient_id": pid,
                    "grade": result["grade"],
                    "confidence": result["confidence"],
                    "low_confidence_flag": result["low_confidence_flag"]
                }
                row.update(result["zone_delay_percent"])
                summary_data.append(row)

                print(f"Grade: {result['grade']}, Confidence: {result['confidence']:.4f}")

            except Exception as e:
                print(f"Error processing {pid}: {str(e)}")
                continue

        if not summary_data:
            print("No patients processed successfully.")
            return

        df = pd.DataFrame(summary_data)
        csv_path = os.path.join(output_dir, "summary.csv")
        df.to_csv(csv_path, index=False)
        print(f"CSV summary saved: {csv_path}")

        if export_excel:
            h = os.path.join(output_dir, "summary.xlsx")
            with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
                df.to_excel(writer, index=False, sheet_name="EIT Analysis")
            apply_excel_color(excel_path)
            print(f"Excel summary saved: {excel_path}")

        print(f"Batch analysis completed. Processed {len(summary_data)} patients.")

    def main():
        parser = argparse.ArgumentParser(description="Batch EIT analysis tool")
        parser.add_argument("--data_dir", required=True, help="Directory containing patient data folders")
        parser.add_argument("--model_path", required=True, help="Path to trained model (.pth)")
        parser.add_argument("--output_dir", required=True, help="Directory to save results")
        parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Computation device")
        parser.add_argument("--export_excel", action="store_true", help="Export results to Excel with color formatting")
        args = parser.parse_args()

        if args.device == "cuda" and torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"

        print("=" * 60)
        print("EIT Batch Analysis Tool")
        print("=" * 60)
        print(f"Data directory: {args.data_dir}")
        print(f"Model path: {args.model_path}")
        print(f"Output directory: {args.output_dir}")
        print(f"Device: {device}")
        print(f"Export Excel: {args.export_excel}")
        print("=" * 60)

        batch_analyze(args.data_dir, args.model_path, args.output_dir, device=device, export_excel=args.export_excel)

    if __name__ == "__main__":
        main()