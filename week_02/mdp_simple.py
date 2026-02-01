import numpy as np

print("="*60)
print("WELCOME TO MULTI-ECHELON INVENTORY OPTIMIZATION!")
print("="*60)
print("\nThis is your first MDP project!")
print("Let's make sure everything works...\n")

# Test that numpy works
test_array = np.array([1, 2, 3, 4, 5])
print("✓ NumPy is working!")
print(f"  Test array: {test_array}")
print(f"  Average: {np.mean(test_array)}")

# Test random number generation
random_demand = np.random.poisson(15)  # Simulate customer demand
print(f"\n✓ Random number generation works!")
print(f"  Simulated customer demand: {random_demand} customers")

print("\n🎉 Everything is set up correctly!")
print("Ready to build your MDP!\n")