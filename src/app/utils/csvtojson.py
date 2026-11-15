import json
import csv
from datetime import datetime
import pandas as pd
from pathlib import Path


class CSVtoJSON:
    def __init__(self, file_path: str):
        self.file_path = file_path
    
    def convert_to_json(self) -> dict:
        """
        Convert csv type input file to json format

        Returns:
            dict: contains path to csv file
        """

        output_file = r"../path/to/file"

        with open(self.file_path, "r") as input_file:
            reader = csv.DictReader(input_file)

            with open(output_file, "a") as output_file:
                for row in reader:
                    for i in row.keys():
                        if i.lower() != "date":
                            row[i] = float(row[i])
                    json.dump(row, output_file)
                    output_file.write("\n")


# Unit testing
if __name__ == "__main__":
    obj = CSVtoJSON(
        file_path=r"..\path\to\datacsv"
    )
    obj.convert_to_json()