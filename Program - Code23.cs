using System;
using System.Collections.Generic;
using System.Linq;

namespace HousePricePrediction
{
    internal class Program
    {
        static void Main(string[] args)
        {
            // Model Performance Comparison

            var modelResults = new List<ModelResult>
            {
                new ModelResult
                {
                    ModelName = "SDCA",
                    MAE = 268579.77,
                    RMSE = 411402.83,
                    R2 = 0.5810
                },

                new ModelResult
                {
                    ModelName = "FastTree",
                    MAE = 171771.92,
                    RMSE = 296842.06,
                    R2 = 0.7818
                },

                new ModelResult
                {
                    ModelName = "FastForest",
                    MAE = 233710.50,
                    RMSE = 373318.07,
                    R2 = 0.6550
                },

                new ModelResult
                {
                    ModelName = "LightGBM",
                    MAE = 164023.29,
                    RMSE = 288488.21,
                    R2 = 0.7940
                }
            };

            Console.WriteLine("==============================================");
            Console.WriteLine("       MODEL PERFORMANCE COMPARISON");
            Console.WriteLine("==============================================");

            Console.WriteLine(
                "{0,-15} {1,15} {2,15} {3,10}",
                "Model",
                "MAE (AUD)",
                "RMSE (AUD)",
                "R²");

            Console.WriteLine(
                "--------------------------------------------------------------");

            foreach (var result in modelResults)
            {
                Console.WriteLine(
                    "{0,-15} {1,15:N2} {2,15:N2} {3,10:F4}",
                    result.ModelName,
                    result.MAE,
                    result.RMSE,
                    result.R2);
            }

            Console.WriteLine(
                "--------------------------------------------------------------");

            // Identify the model with the highest R² value
            var bestModel = modelResults
                .OrderByDescending(result => result.R2)
                .First();

            Console.WriteLine();

            Console.WriteLine("Best Model Based on R²:");
            Console.WriteLine(bestModel.ModelName);

            Console.WriteLine(
                $"R²: {bestModel.R2:F4}");

            Console.WriteLine(
                $"MAE: {bestModel.MAE:N2} AUD");

            Console.WriteLine(
                $"RMSE: {bestModel.RMSE:N2} AUD");

            Console.WriteLine();
            Console.WriteLine("Comparison completed.");

            Console.ReadLine();
        }
    }

    public class ModelResult
    {
        public string ModelName { get; set; } = string.Empty;

        public double MAE { get; set; }

        public double RMSE { get; set; }

        public double R2 { get; set; }
    }
}