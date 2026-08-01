There are two folders for two simulations using FLOWER, starting from the exchange of simple matrices to more advanced combined federated learning algorithms. 

Here is the overview (the details are in their respective folders):

FlowerNumbers: Demonstrates a basic Flower federated learning setup where the server sends customized matrices to clients based on identity, e.g., client_V receives twice the average matrix, while others get the average. Useful for understanding client-specific customization.

FlowerNumbers_alt_rounds: Extends the basic Flower setup by sending customized matrices to clients in alternating rounds for dynamic server-client interactions over time.