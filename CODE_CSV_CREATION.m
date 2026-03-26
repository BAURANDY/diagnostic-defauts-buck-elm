

clear; clc;

%% ---------------- PARAMETRES GENERAUX ----------------
modelName = 'SIM_Fault';

% Chemin principal de travail
baseFolder = 'D:\MEMOIRES\TFE\SIMULATION';

% Se placer dans le dossier de simulation
cd(baseFolder);

% Dossier de sortie place directement dans SIMULATION
outputFolder = fullfile(baseFolder, 'RESULTATS_252_SCENARIOS');

% Noms exacts des signaux logges dans le modele
signalNames = {'Vpv','Ipv','Vin','Iin','VLoad','ILoad','Vbat','Ibat','IL','IC','ID','Cmd'};

% Nombre de workers souhaites
nWorkers = 2;

%% ---------------- PREPARATION DOSSIER ----------------
if ~exist(outputFolder, 'dir')
    mkdir(outputFolder);
end

% Nettoyage ancien recapitulatif s'il existe
logFile = fullfile(outputFolder, 'liste_patterns_generes.txt');
if exist(logFile, 'file')
    delete(logFile);
end

%% ---------------- CHARGEMENT MODELE ----------------
load_system(modelName);

% Activer le signal logging
set_param(modelName, 'SignalLogging', 'on');
set_param(modelName, 'SignalLoggingName', 'logsout');

%% ---------------- GENERATION DES 252 PATTERNS ----------------
% Il existe exactement 252 combinaisons uniques de longueur 10
% avec 5 fois "1" et 5 fois "0". On les genere toutes puis on les melange.
rng('shuffle');

combIdx = nchoosek(1:10, 5);
nCases  = size(combIdx, 1);

allPatterns = zeros(nCases, 10);
for i = 1:nCases
    allPatterns(i, combIdx(i, :)) = 1;
end

randOrder   = randperm(nCases);
Pattern_252 = allPatterns(randOrder, :);

% Sauvegarde de la matrice des patterns
save(fullfile(outputFolder, 'Pattern_252_random_order.mat'), 'Pattern_252');

% Sauvegarde lisible des patterns
fid = fopen(logFile, 'w');
for i = 1:nCases
    fprintf(fid, '%03d ; ', i);
    fprintf(fid, '%d', Pattern_252(i,:));
    fprintf(fid, '\n');
end
fclose(fid);

disp(['Nombre total de scenarios generes : ', num2str(nCases)]);

%% ---------------- PREPARATION DES ENTREES DE SIMULATION ----------------
in(nCases,1) = Simulink.SimulationInput(modelName);

for i = 1:nCases
    Pattern = Pattern_252(i,:);
    patternStr = sprintf('%d', Pattern);

    in(i) = Simulink.SimulationInput(modelName);
    in(i) = in(i).setVariable('Pattern', Pattern);
    in(i) = in(i).setUserString(['SIM_FAULT_pattern_' patternStr]);
end

%% ---------------- OUVERTURE DU POOL PARALLELE ----------------
p = gcp('nocreate');
if ~isempty(p)
    delete(p);
end
parpool(nWorkers);

%% ---------------- SIMULATION PARALLELE ----------------
simOut = parsim(in, ...
    'ShowProgress', 'on', ...
    'UseFastRestart', 'on');

disp('Simulations paralleles terminees.');

%% ---------------- CREATION DIRECTE DES CSV ----------------
for i = 1:nCases

    % Nom du scenario
    Pattern = Pattern_252(i,:);
    patternStr = sprintf('%d', Pattern);
    scenarioName = ['SIM_FAULT_pattern_' patternStr];

    % Verifier si la simulation a reussi
    if ~isempty(simOut(i).ErrorMessage)
        warning('Erreur dans la simulation %s : %s', scenarioName, simOut(i).ErrorMessage);
        continue;
    end

    % Recuperer logsout
    logs = simOut(i).logsout;

    % Recuperer le premier signal pour le temps de reference
    sig0 = logs.get(signalNames{1});
    if isempty(sig0)
        warning('Signal %s introuvable pour %s', signalNames{1}, scenarioName);
        continue;
    end

    ts0 = sig0.Values;
    time = ts0.Time(:);

    % Construire matrice de donnees : Time + signaux
    dataMatrix = time;
    headers = {'Time'};

    for k = 1:numel(signalNames)
        sig = logs.get(signalNames{k});

        if isempty(sig)
            warning('Signal %s introuvable dans logsout pour %s. Colonne NaN.', signalNames{k}, scenarioName);
            dataCol = nan(size(time));
        else
            ts = sig.Values;
            values = ts.Data;

            if isvector(values)
                dataCol = values(:);
            else
                sz = size(values);
                if sz(1) == numel(time)
                    dataCol = values(:,1);
                else
                    dataCol = values(:);
                    if numel(dataCol) ~= numel(time)
                        dataCol = nan(size(time));
                    end
                end
            end

            % Interpolation si besoin
            if numel(dataCol) ~= numel(time)
                try
                    dataCol = interp1(ts.Time(:), dataCol(:), time, 'linear', 'extrap');
                catch
                    dataCol = nan(size(time));
                end
            end
        end

        dataMatrix = [dataMatrix, dataCol];
        headers{end+1} = signalNames{k};
    end

    % Ecriture CSV avec en-tete
    csvFile = fullfile(outputFolder, [scenarioName '.csv']);

    fid = fopen(csvFile, 'w');
    fprintf(fid, '%s', headers{1});
    for h = 2:numel(headers)
        fprintf(fid, ',%s', headers{h});
    end
    fprintf(fid, '\n');
    fclose(fid);

    dlmwrite(csvFile, dataMatrix, '-append');
end

disp('Creation des fichiers CSV terminee.');
disp(['Dossier de sortie : ', outputFolder]);