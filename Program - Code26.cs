using System;
using System.IO;
using System.Linq;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace HousePricePrediction
{
    internal class Program
    {
        static void Main(string[] args)
        {
            // House Price Prediction

            MLContext mlContext = new MLContext(seed: 42);

            // Define the corrected dataset folder
            string dataFolder = Path.GetFullPath(
                Path.Combine(
                    AppDomain.CurrentDomain.BaseDirectory,
                    "..", "..", "..",
                    "Data",
                    "Corrected_Data"));

            string modelPath = Path.Combine(
                dataFolder,
                "LightGBM_FinalModel.zip");

            string testingPath = Path.Combine(
                dataFolder,
                "Melbourne_housing_Testing_Final.csv");

            // Load saved model

            ITransformer trainedModel =
                mlContext.Model.Load(
                    modelPath,
                    out DataViewSchema modelSchema);

            Console.WriteLine("Final LightGBM model loaded successfully.");

            // Load testing daata

            IDataView testingData =
                mlContext.Data.LoadFromTextFile<HouseData>(
                    testingPath,
                    hasHeader: true,
                    separatorChar: ',',
                    allowQuoting: true);

            Console.WriteLine("Testing dataset loaded successfully.");

            // generate predictions

            IDataView predictions =
                trainedModel.Transform(testingData);

            var predictionResults =
                mlContext.Data.CreateEnumerable<PredictionOutput>(
                    predictions,
                    reuseRowObject: false)
                .Take(5)
                .ToList();

            // display predictions results

            Console.WriteLine();
            Console.WriteLine("==============================================");
            Console.WriteLine("          HOUSE PRICE PREDICTIONS");
            Console.WriteLine("==============================================");

            Console.WriteLine(
                "{0,-10} {1,20} {2,20} {3,20}",
                "House",
                "Actual Price",
                "Predicted Price",
                "Difference");

            Console.WriteLine(
                "--------------------------------------------------------------------------");

            int houseNumber = 1;

            foreach (var result in predictionResults)
            {
                double difference =
                    result.PredictedPrice - result.ActualPrice;

                Console.WriteLine(
                    "{0,-10} {1,20:N2} {2,20:N2} {3,20:N2}",
                    houseNumber,
                    result.ActualPrice,
                    result.PredictedPrice,
                    difference);

                houseNumber++;
            }

            Console.WriteLine(
                "--------------------------------------------------------------------------");

            Console.WriteLine();
            Console.WriteLine("House-price prediction completed.");

            Console.ReadLine();
        }
    }


    public class HouseData
    {
        [LoadColumn(0)]
        public string Suburb { get; set; } = string.Empty;

        [LoadColumn(1)]
        public string Address { get; set; } = string.Empty;

        [LoadColumn(2)]
        public float Rooms { get; set; }

        [LoadColumn(3)]
        public string Type { get; set; } = string.Empty;

        [LoadColumn(4)]
        public float Price { get; set; }

        [LoadColumn(5)]
        public string Method { get; set; } = string.Empty;

        [LoadColumn(6)]
        public string SellerG { get; set; } = string.Empty;

        [LoadColumn(7)]
        public string Date { get; set; } = string.Empty;

        [LoadColumn(8)]
        public float Distance { get; set; }

        [LoadColumn(9)]
        public float Postcode { get; set; }

        [LoadColumn(10)]
        public float Bedroom2 { get; set; }

        [LoadColumn(11)]
        public float Bathroom { get; set; }

        [LoadColumn(12)]
        public float Car { get; set; }

        [LoadColumn(13)]
        public float Landsize { get; set; }

        [LoadColumn(14)]
        public float BuildingArea { get; set; }

        [LoadColumn(15)]
        public float YearBuilt { get; set; }

        [LoadColumn(16)]
        public string CouncilArea { get; set; } = string.Empty;

        [LoadColumn(17)]
        public float Lattitude { get; set; }

        [LoadColumn(18)]
        public float Longtitude { get; set; }

        [LoadColumn(19)]
        public string Regionname { get; set; } = string.Empty;

        [LoadColumn(20)]
        public float Propertycount { get; set; }
    }

    // ==========================================
    // PREDICTION OUTPUT CLASS
    // ==========================================

    public class PredictionOutput
    {
        [ColumnName("Price")]
        public float ActualPrice { get; set; }

        [ColumnName("Score")]
        public float PredictedPrice { get; set; }
    }
}