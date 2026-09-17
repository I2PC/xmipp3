/***************************************************************************
 *
 * Authors:     Federico P. de Isidro-Gomez (federico.pdeisidro@astx.com)
 *
 * Unidad de  Bioinformatica of Centro Nacional de Biotecnologia , CSIC
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program; if not, write to the Free Software
 * Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA
 * 02111-1307  USA
 *
 *  All comments concerning this program package may be sent to the
 *  e-mail address 'xmipp@cnb.csic.es'
 ***************************************************************************/

 #include "statistical_map.h"
 #include "core/metadata_extension.h"
 #include "core/multidim_array.h"
 #include "core/xmipp_fftw.h"
 #include "data/filters.h"
 #include "data/morphology.h"
#include <iostream>
#include <string>
#include <chrono>
#include <cmath>
#include <random>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <algorithm>




// I/O methods ===================================================================
void ProgStatisticalMap::readParams()
{
    fn_mapPool = getParam("-i");
    fn_mapPool_statistical = getParam("--input_mapPool");
    fn_oroot = getParam("--oroot");
    sampling_rate = getDoubleParam("--sampling_rate");
    significance_thr = getDoubleParam("--significance_thr");
    signal_std_thr = getDoubleParam("--signal_std_thr");

    if (checkParam("--protein_mask") && checkParam("--protein_radius"))
    {
        REPORT_ERROR(ERR_ARG_INCORRECT,"--protein_mask and --protein_radius are excluyent");
    }
    else if (checkParam("--protein_mask"))
    {
        fn_mask = getParam("--protein_mask");
        proteinMaskProvided = true;
    }
    else
    {
        protein_radius = getDoubleParam("--protein_radius");
    }

    if (checkParam("--remove_dust_size"))
    {
        remove_small_components = true;
        remove_small_components_size = getIntParam("--remove_dust_size");
    }
     else
    {
        remove_small_components = false;
    }
}

void ProgStatisticalMap::show() const
{
    if (!verbose)
        return;

    std::string maskMessage;


    if (proteinMaskProvided) 
    {
        maskMessage = "Input mask for ROI definition:\t" + fn_mask;
    } 
    else 
    {
        maskMessage = "Protein radius for ROI definition:\t" + std::to_string(protein_radius);
    }

	std::cout
    << std::endl
	<< "Input metadata with map pool for analysis:\t" << fn_mapPool << std::endl
	<< "Input metadata with map pool for statistical map calculation:\t" << fn_mapPool_statistical << std::endl
	<< "Output location for statistical volumes:\t" << fn_oroot << std::endl
    << maskMessage << std::endl
	<< "Sampling rate:\t" << sampling_rate << std::endl
	<< "Significance Z-score threshold:\t" << significance_thr << std::endl;

    if (remove_small_components)
    {
        std::cout << "Remove small components in different mask: Yes (size: " << remove_small_components_size << " voxels)" << std::endl;
    }
    else
    {
        std::cout << "Remove small components in different mask: No" << std::endl;
    }
}

void ProgStatisticalMap::defineParams()
{
	//Usage
    addUsageLine("This algorithm computes a statistical map that characterize the input map pool for posterior comparison \
                  to new map pool to characterize the likelyness of its densities.");

    //Parameters
    addParamsLine("-i <i=\"\">                                : Input metadata containing volumes to analyze against the calculated statical map.");
    addParamsLine("--input_mapPool <input_mapPool=\"\">       : Input metadata containing map pool for statistical map calculation.");
    addParamsLine("--oroot <oroot=\"\">                       : Location for saving output.");
    addParamsLine("--sampling_rate <sampling_rate=1.0>        : Sampling rate of the input of maps.");
    addParamsLine("[--protein_radius <protein_radius=-1>]     : Protein radius (in Angstroms) defining a ROI for analysis. By default considers the whole volume. Excluyent with --protein_mask.");
    addParamsLine("[--protein_mask <protein_mask=\"\">]       : Maks containing the ROI of the protein for analysis. Excluyent with --protein_radius.");
    addParamsLine("[--significance_thr <significance_thr=3>]  : Z-score threshold to consider a region significantly different.");
    addParamsLine("[--remove_dust_size <remove_dust_size=5>]  : Remove small components in the outlier detected regions. Usefull in very flexible and/or noisy domains. Expect less agressive more estable correction.");
    addParamsLine("[--signal_std_thr <signal_std_thr=1.6>]    : Threshold number of sigma's (standard deviation) to consider voxels as signal. Modify if maps presents narrower/wider dynamic range.");
}

void ProgStatisticalMap::writeStatisticalMap() 
{
    avgVolume.MDMainHeader.setValue(MDL_SAMPLINGRATE_X, sampling_rate);
    avgVolume.MDMainHeader.setValue(MDL_SAMPLINGRATE_Y, sampling_rate);
    avgVolume.MDMainHeader.setValue(MDL_SAMPLINGRATE_Z, sampling_rate);
    avgVolume.write(fn_out_avg_map);

    stdVolume.MDMainHeader.setValue(MDL_SAMPLINGRATE_X, sampling_rate);
    stdVolume.MDMainHeader.setValue(MDL_SAMPLINGRATE_Y, sampling_rate);
    stdVolume.MDMainHeader.setValue(MDL_SAMPLINGRATE_Z, sampling_rate);
    stdVolume.write(fn_out_std_map);

    #ifdef DEBUG_OUTPUT_FILES
    std::cout << "    Statistical map saved at: " << fn_out_avg_map << " and " << fn_out_std_map<<std::endl;
    #endif
}

void ProgStatisticalMap::writeMedianMap() 
{
    medianMap.MDMainHeader.setValue(MDL_SAMPLINGRATE_X, sampling_rate);
    medianMap.MDMainHeader.setValue(MDL_SAMPLINGRATE_Y, sampling_rate);
    medianMap.MDMainHeader.setValue(MDL_SAMPLINGRATE_Z, sampling_rate);
    medianMap.write(fn_out_median_map);

    #ifdef DEBUG_OUTPUT_FILES
    std::cout << "    Median map saved at: " << fn_out_median_map << std::endl;
    #endif
}

void ProgStatisticalMap::writeMadMap() 
{
    MADMap.MDMainHeader.setValue(MDL_SAMPLINGRATE_X, sampling_rate);
    MADMap.MDMainHeader.setValue(MDL_SAMPLINGRATE_Y, sampling_rate);
    MADMap.MDMainHeader.setValue(MDL_SAMPLINGRATE_Z, sampling_rate);
    MADMap.write(fn_out_mad_map);

    #ifdef DEBUG_OUTPUT_FILES
    std::cout << "    MAD map saved at: " << fn_out_mad_map << std::endl;
    #endif
}

void ProgStatisticalMap::writeZscoresMap(FileName fnIn)
{
    // ---- Basic sanity checks ----
    if (fn_oroot.empty())
        throw std::runtime_error("Output root directory 'fn_oroot' is empty.");

    // ---- Extract base name (without path, without extension) ----
    size_t lastSlashPos = fnIn.find_last_of("/\\");
    if (lastSlashPos == FileName::npos) {
        lastSlashPos = static_cast<size_t>(-1); // so lastSlashPos + 1 == 0
    }

    size_t lastDotPos = fnIn.find_last_of('.');
    if (lastDotPos == FileName::npos || lastDotPos <= lastSlashPos) {
        // No extension or dot is part of the path segment: treat whole filename as base
        lastDotPos = fnIn.size();
    }

    FileName base = fnIn.substr(lastSlashPos + 1, lastDotPos - lastSlashPos - 1);

    // ---- Build the output directory prefix with exactly one separator ----
    const bool rootHasSep = (fn_oroot.back() == '/' || fn_oroot.back() == '\\');
    const FileName sep = rootHasSep ? "" : FileName("/");

    // ---- Try candidates until we find a free name ----
    FileName fnOut;
    for (int counter = 0;; ++counter) {
        if (counter == 0) {
            fnOut = fn_oroot + sep + base + "_Zscores.mrc";
        } else {
            fnOut = fn_oroot + sep + base + "_Zscores_" + std::to_string(counter) + ".mrc";
        }

        // If file does not exist, we can write to it
        std::ifstream test(fnOut);
        if (!test.good()) {
            break;
        }
        // else keep looping and try the next suffix
    }

    // ---- Write output Z-scores volume ----
    V_Zscores.MDMainHeader.setValue(MDL_SAMPLINGRATE_X, sampling_rate);
    V_Zscores.MDMainHeader.setValue(MDL_SAMPLINGRATE_Y, sampling_rate);
    V_Zscores.MDMainHeader.setValue(MDL_SAMPLINGRATE_Z, sampling_rate);
    V_Zscores.write(fnOut);

    #ifdef DEBUG_OUTPUT_FILES
    std::cout << "    Z-scores map saved at: " << fnOut << std::endl;
    #endif
}

void ProgStatisticalMap::writeZscoresMADMap(FileName fnIn)
{
    // ---- Basic sanity checks ----
    if (fn_oroot.empty())
        throw std::runtime_error("Output root directory 'fn_oroot' is empty.");

    // ---- Extract base name (without path, without extension) ----
    size_t lastSlashPos = fnIn.find_last_of("/\\");
    if (lastSlashPos == FileName::npos) {
        lastSlashPos = static_cast<size_t>(-1); // ensures substr starts at 0
    }

    size_t lastDotPos = fnIn.find_last_of('.');
    if (lastDotPos == FileName::npos || lastDotPos <= lastSlashPos) {
        // No extension or dot is part of the path segment: treat whole filename as base
        lastDotPos = fnIn.size();
    }

    FileName base = fnIn.substr(lastSlashPos + 1, lastDotPos - lastSlashPos - 1);

    // ---- Build the output directory prefix with exactly one separator ----
    const bool rootHasSep = (fn_oroot.back() == '/' || fn_oroot.back() == '\\');
    const FileName sep = rootHasSep ? "" : FileName("/");

    // ---- Try candidates until we find a free name ----
    FileName fnOut;
    for (int counter = 0;; ++counter) {
        if (counter == 0) {
            fnOut = fn_oroot + sep + base + "_ZscoresMAD.mrc";
        } else {
            fnOut = fn_oroot + sep + base + "_ZscoresMAD_" + std::to_string(counter) + ".mrc";
        }

        std::ifstream test(fnOut);
        if (!test.good()) {
            break; // free name found
        }
        // else keep looping and try the next suffix
    }

    // ---- Write output Z-scores MAD volume ----
    V_ZscoresMAD.MDMainHeader.setValue(MDL_SAMPLINGRATE_X, sampling_rate);
    V_ZscoresMAD.MDMainHeader.setValue(MDL_SAMPLINGRATE_Y, sampling_rate);
    V_ZscoresMAD.MDMainHeader.setValue(MDL_SAMPLINGRATE_Z, sampling_rate);
    V_ZscoresMAD.write(fnOut);

    #ifdef DEBUG_OUTPUT_FILES
    std::cout << "    Z-scores MAD map saved at: " << fnOut << std::endl;
       #endif
}

void ProgStatisticalMap::writeWeightedMap(FileName fnIn) 
{
    // Compose filename
    size_t lastSlashPos = fnIn.find_last_of("/\\");
    size_t lastDotPos = fnIn.find_last_of('.');

    FileName newFileName = fnIn.substr(lastSlashPos + 1, lastDotPos - lastSlashPos - 1) + "_weighted.mrc";
    FileName fnOut = fn_oroot + (fn_oroot.back() == '/' || fn_oroot.back() == '\\' ? "" : "/") + newFileName;

    // Check if file already existes (the same pool map might contain to identical filenames
    int counter = 1;
    while (std::ifstream(fnOut)) 
    {
        fnOut = fn_oroot + (fn_oroot.back() == '/' || fn_oroot.back() == '\\' ? "" : "/") + fnIn.substr(fnIn.find_last_of("/\\") + 1, fnIn.find_last_of('.') - fnIn.find_last_of("/\\") - 1) + "_weighted_" + std::to_string(counter++) + ".mrc";
    }

    //Write output weighted volume
    V.MDMainHeader.setValue(MDL_SAMPLINGRATE_X, sampling_rate);
    V.MDMainHeader.setValue(MDL_SAMPLINGRATE_Y, sampling_rate);
    V.MDMainHeader.setValue(MDL_SAMPLINGRATE_Z, sampling_rate);
    V.write(fnOut);
}


void ProgStatisticalMap::writeMask(FileName fnIn)
{
    // Compose filename base
    size_t lastSlashPos = fnIn.find_last_of("/\\");
    size_t lastDotPos   = fnIn.find_last_of('.');

    const FileName baseName = fnIn.substr(
        lastSlashPos == FileName::npos ? 0 : lastSlashPos + 1,
        (lastDotPos == FileName::npos ? fnIn.size() : lastDotPos) -
        (lastSlashPos == FileName::npos ? 0 : lastSlashPos + 1)
    );

    const bool rootHasSep = !fn_oroot.empty() &&
                            (fn_oroot.back() == '/' || fn_oroot.back() == '\\');
    const FileName rootPrefix = fn_oroot + (rootHasSep ? "" : "/");

    // 1) Coincident Mask
    FileName fn_out_coincident_mask = rootPrefix + baseName + "_coincidentMask.mrc";
    {
        int counter = 1;
        while (std::ifstream(fn_out_coincident_mask))
            fn_out_coincident_mask = rootPrefix + baseName + "_coincidentMask_" + std::to_string(counter++) + ".mrc";
    }

    // 2) Different Mask
    FileName fn_out_different_mask = rootPrefix + baseName + "_differentMask.mrc";
    {
        int counter = 1;
        while (std::ifstream(fn_out_different_mask))
            fn_out_different_mask = rootPrefix + baseName + "_differentMask_" + std::to_string(counter++) + ".mrc";
    }

    // 2) Different Dilated Mask (different mask + background)
    FileName fn_out_different_mask_dilated = rootPrefix + baseName + "_differentMask_dilated.mrc";
    {
        int counter = 1;
        while (std::ifstream(fn_out_different_mask_dilated))
            fn_out_different_mask_dilated = rootPrefix + baseName + "_differentMask_dilated_" + std::to_string(counter++) + ".mrc";
    }

    // Write header in output masks
    {
        Image<int> saveMask;
        saveMask() = coincidentMask;
        saveMask.MDMainHeader.setValue(MDL_SAMPLINGRATE_X, sampling_rate);
        saveMask.MDMainHeader.setValue(MDL_SAMPLINGRATE_Y, sampling_rate);
        saveMask.MDMainHeader.setValue(MDL_SAMPLINGRATE_Z, sampling_rate);
        saveMask.write(fn_out_coincident_mask);

        saveMask() = differentMask;
        saveMask.MDMainHeader.setValue(MDL_SAMPLINGRATE_X, sampling_rate);
        saveMask.MDMainHeader.setValue(MDL_SAMPLINGRATE_Y, sampling_rate);
        saveMask.MDMainHeader.setValue(MDL_SAMPLINGRATE_Z, sampling_rate);
        saveMask.write(fn_out_different_mask);

        saveMask() = differentMask_dilated;
        saveMask.MDMainHeader.setValue(MDL_SAMPLINGRATE_X, sampling_rate);
        saveMask.MDMainHeader.setValue(MDL_SAMPLINGRATE_Y, sampling_rate);
        saveMask.MDMainHeader.setValue(MDL_SAMPLINGRATE_Z, sampling_rate);
        saveMask.write(fn_out_different_mask_dilated);
    }

    #ifdef DEBUG_OUTPUT_FILES
    std::cout << "    Coincident mask saved at: " << fn_out_coincident_mask << std::endl;
    std::cout << "    Different  mask saved at: " << fn_out_different_mask << std::endl;
    #endif
}


void ProgStatisticalMap::writeCalculatedParamsJson()
{
    // Write calculated parameters JSON (no debug traces)
    // Attempt to get output directory from fn_oroot. Fall back to current directory if empty.
    std::string outdir;
    {
        std::ostringstream oss;
        oss << fn_oroot;
        outdir = oss.str();
    }
    if (outdir.empty()) outdir = ".";

    std::string outfn = outdir + "/calculatedParams.json";

    std::ofstream ofs(outfn);
    if (ofs.is_open()) {
        ofs << std::fixed << std::setprecision(6);
        ofs << "{\n";

        // Write FSCoh threshold and values
        ofs << "  \"FSCoh_thr\": " << fscoh.FSCoh_thr << ",\n";
        ofs << "  \"FSCoh_resolution\": " << fscoh.FSCoh_res << ",\n";
        ofs << "  \"FSCoh_values\": [";
        bool first = true;
        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(fscoh.FSCoh)
        {
            if (!first) ofs << ", ";
            ofs << DIRECT_MULTIDIM_ELEM(fscoh.FSCoh, n);
            first = false;
        }
        ofs << "],\n";

        // Write FSCoh frequency vector (stored in fscoh)
        ofs << "  \"FSCoh_freq_physical\": [";
        first = true;
        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(fscoh.FSCoh_freq_physical)
        {
            if (!first)
                ofs << ", ";
        
            double v = DIRECT_MULTIDIM_ELEM(fscoh.FSCoh_freq_physical, n);
        
            if (std::isnan(v))
                ofs << "NaN";
            else if (std::isinf(v))
                ofs << (v > 0 ? "Infinity" : "-Infinity");
            else
                ofs << v;
        
            first = false;
        }
        ofs << "],\n";

        // Write frequency vector units
        ofs << "  \"freq_physical_unit\": \"1/A\",\n";

        // Write per-map POFs. Note: calculatedPOFs is accumulated at each weightMap call
        ofs << "  \"mapPOFs\": {\n";
        for (size_t i = 0; i < calculatedPOFs.size(); ++i) {
            std::ostringstream name;
            name << calculatedPOFs[i].first;
            ofs << "    \"" << name.str() << "\": " << calculatedPOFs[i].second;
            if (i + 1 < calculatedPOFs.size()) ofs << ",\n";
            else ofs << "\n";
        }
        ofs << "  }\n";

        ofs << "}\n";
        ofs.close();
        #ifdef VERBOSE_OUTPUT
        std::cout << "Wrote calculated parameters to: " << outfn << std::endl;
        #endif
    }
    else
    {
        std::cerr << "[WARN] Could not open JSON output file: " << outfn << std::endl;
    }
    // JSON writer finished
}


// Main method ===================================================================
void ProgStatisticalMap::run()
{
	auto t1 = std::chrono::high_resolution_clock::now();
    show();

    calculateFSCoh();

    // ---
    // Calculate statistical map
    // ---
    #ifdef VERBOSE_OUTPUT
    std::cout << "\n---Analyzing input map pool for statistical characterization---" << std::endl;
    #endif
    
    mapPoolMD.read(fn_mapPool_statistical);
    Ndim = mapPoolMD.size();
    size_t volCounter = 0;

    for (const auto& row : mapPoolMD)
	{
        row.getValue(MDL_IMAGE, fn_V);

        #ifdef VERBOSE_OUTPUT
        std::cout << "    Processing volume " << fn_V << " for statistical pool characterization" << std::endl;
        #endif

        V.clear();
        V.read(fn_V); 

        if (!dimInitialized)
        {
            // Generate side info
            generateSideInfo();

            #ifdef DEBUG_DIM
            std::cout 
            << "Xdim: " << Xdim << std::endl
            << "Ydim: " << Ydim << std::endl
            << "Zdim: " << Zdim << std::endl
            << "Ndim: " << Ndim << std::endl;
            #endif

            referenceMapPool().initZeros(Ndim, Zdim, Ydim, Xdim);
            avgVolume().initZeros(Zdim, Ydim, Xdim);
            stdVolume().initZeros(Zdim, Ydim, Xdim);
            medianMap().initZeros(Zdim, Ydim, Xdim);
            MADMap().initZeros(Zdim, Ydim, Xdim);
            V_ZscoresMAD().initZeros(Zdim, Ydim, Xdim);

            dimInitialized = true;
        }

        preprocessMap(fn_V);
        processStaticalMap();

        // Load preprocess map in reference map pool
        for(size_t k = 0; k < Zdim; k++)
	    {
            for(size_t j = 0; j <Xdim; j++)
            {
                for(size_t i = 0; i < Ydim; i++)
                {
                    DIRECT_NZYX_ELEM(referenceMapPool(), volCounter, k, i, j) = DIRECT_ZYX_ELEM(V(), k, i, j);
                }
            }
        }

        volCounter++;
    }

    #ifdef VERBOSE_OUTPUT
    std::cout << std::endl;
    #endif

    // Calculate median map
    computeMedianMap();
    writeMedianMap();

    computemMADMap();
    writeMadMap();

    computeStatisticalMaps();
    writeStatisticalMap();

    #ifdef VERBOSE_OUTPUT
    std::cout << "\nInput map pool statistically chracterized succesfully!!" << std::endl;
    #endif

    // ---
    // Compare input maps against statistical map
    // ---
    #ifdef VERBOSE_OUTPUT
    std::cout << "\n---Comparing input map pool against statistical map---" << std::endl;
    #endif

    mapPoolMD.read(fn_mapPool);

    for (const auto& row : mapPoolMD)
	{
        row.getValue(MDL_IMAGE, fn_V);

        #ifdef VERBOSE_OUTPUT
        std::cout << "    Analyzing volume " << fn_V << " against statistical map" << std::endl;
        #endif

        V.clear();
        V.read(fn_V);

        preprocessMap(fn_V);

        V_Zscores().initZeros(Zdim, Ydim, Xdim);
        coincidentMask.initZeros(Zdim, Ydim, Xdim);
        differentMask.initZeros(Zdim, Ydim, Xdim);
        V_ZscoresMAD().initZeros(Zdim, Ydim, Xdim);
        
        calculateZscoreMADMap();
        writeZscoresMADMap(fn_V);
        writeZscoresMap(fn_V);

        weightMap();
        // store POF for this input map (fn_V) into calculatedPOFs
        calculatedPOFs.emplace_back(fn_V, partialOccupancyFactor);
        writeWeightedMap(fn_V);
        writeMask(fn_V);

        #ifdef VERBOSE_OUTPUT
        std::cout << std::endl;
        #endif
    }

    #ifdef VERBOSE_OUTPUT
    std::cout << "Input maps succesfully analyzed!\n" << std::endl;
    #endif

    // Write the calculated parameters (FSCoh + per-map POFs) once after all maps processed
    writeCalculatedParamsJson();

    auto t2 = std::chrono::high_resolution_clock::now();
    auto ms_int = std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1);

 	std::cout << "Execution time: " << ms_int.count() << " ms" << std::endl;
}


// Core methods ===================================================================
void ProgStatisticalMap::calculateFSCoh()
{
	// Initialize FSCoh detector
    fscoh.fn_mapPool = fn_mapPool_statistical;
    fscoh.fn_oroot = fn_oroot;
    fscoh.sampling_rate = sampling_rate;

	#ifdef VERBOSE_OUTPUT
	std::cout << "\n---Calculate FSCoh---" << std::endl;
	#endif

	fscoh.run();

	#ifdef VERBOSE_OUTPUT
	std::cout << "FSCoh caluclated successfully!" << std::endl;
    #endif
}

void ProgStatisticalMap::preprocessMap(FileName fnIn)
{
    #ifdef DEBUG_PREPROCESS
    std::cout << "    Preprocessing input map..." << std::endl;
    #endif

    // LPF map up to coherent resolution threshold (remove uncoherent frequencies)
    FourierTransformer ft;
    MultidimArray<std::complex<double>> V_ft;
	ft.FourierTransform(V(), V_ft, false);

    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(V_ft)
    {
        if (DIRECT_MULTIDIM_ELEM(fscoh.freqMap, n) > fscoh.indexThr)
        {
            DIRECT_MULTIDIM_ELEM(V_ft,  n) = 0;
        }
    }

    ft.inverseFourierTransform();

    #ifdef DEBUG_PREPROCESS
    std::cout << "    Low-pass filtering applied up to frequency index: " << fscoh.indexThr << std::endl;
    #endif

    // Create mask with only positive values (std>1 in protein radius)
    double avg;
    double std;
    V().computeAvgStdev_within_binary_mask(ROI_mask, avg, std);

    if (proteinMaskProvided) 
    {
        positiveMask = ROI_mask;
    } 
    else 
    {
        positiveMask.initZeros(Zdim, Ydim, Xdim);

        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(V())
        {
            if (DIRECT_MULTIDIM_ELEM(V(), n) > 1 * std && DIRECT_MULTIDIM_ELEM(ROI_mask, n) > 0)
            {
                DIRECT_MULTIDIM_ELEM(positiveMask, n) = 1;
            }
        }
    }

    // Normalize map on positive densities dividing by std
    V().computeAvgStdev_within_binary_mask(positiveMask, avg, std);

    #ifdef DEBUG_PREPROCESS  
    std::cout << "    Normalizing map by stdev value of positive densities: " << std << std::endl;
    #endif

    // Safety check of empty map
    if (avg == 0)
    {
        std::cerr << "  [ERR] Map average null!" << std::endl;
    }
    if (std == 0)
    {
        std::cerr << "  [ERR] Map std null!" << std::endl;
    }


    // Normalize map
    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(V())
    {
        DIRECT_MULTIDIM_ELEM(V(), n) = DIRECT_MULTIDIM_ELEM(V(), n) / std;
    }

    #ifdef DEBUG_OUTPUT_FILES
    // Build base name
    const size_t s = fnIn.find_last_of("/\\");
    const size_t d = fnIn.find_last_of('.');
    const size_t start = (s == FileName::npos ? 0 : s + 1);
    const size_t end = (d == FileName::npos || d <= s ? fnIn.size() : d);
    const FileName base = fnIn.substr(start, end - start);

    // Build output with unique suffix
    const bool hasSep = (!fn_oroot.empty() && (fn_oroot.back() == '/' || fn_oroot.back() == '\\'));
    const FileName sep = hasSep ? "" : "/";
    FileName fnOut;
    for (int i = 0;; ++i) {
        fnOut = fn_oroot + sep + base + "_preprocess" + (i ? "_" + std
            ::to_string(i) : "") + ".mrc";
        std::ifstream f(fnOut);
        if (!f.good()) break;
    }

    V.MDMainHeader.setValue(MDL_SAMPLINGRATE_X, sampling_rate);
    V.MDMainHeader.setValue(MDL_SAMPLINGRATE_Y, sampling_rate);
    V.MDMainHeader.setValue(MDL_SAMPLINGRATE_Z, sampling_rate);
    V.write(fnOut);

    std::cout << "    Preprocessed map saved at: " << fnOut << std::endl;
    #endif
}

void ProgStatisticalMap::processStaticalMap()
{ 
    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(V())
    {
        // Reuse avg and std maps for sum and sum^2 (memory efficient)
        double value = DIRECT_MULTIDIM_ELEM(V(),n);
        DIRECT_MULTIDIM_ELEM(avgVolume(),n) += value;   // sum
        DIRECT_MULTIDIM_ELEM(stdVolume(),n) += value * value;   // sum squared
    }
}

void ProgStatisticalMap::computeMedianMap()
{ 
    #ifdef DEBUG_STATISTICAL_MAP
    std::cout << "    Calculating median map..." << std::endl;
    #endif

    std::vector<double> voxelValues;
    voxelValues.reserve(Ndim);

    // Iterate for every voxel in the volume's shape
    for(size_t k = 0; k < Zdim; k++)
	{
        for(size_t j = 0; j <Xdim; j++)
		{
			for(size_t i = 0; i < Ydim; i++)
            {
                if (DIRECT_ZYX_ELEM(ROI_mask, k, i, j) > 0)
                {
                    for (size_t n = 0; n < Ndim; n++)
                    {
                        voxelValues.push_back(DIRECT_NZYX_ELEM(referenceMapPool(), n, k, i, j));
                    }

                    DIRECT_ZYX_ELEM(medianMap(), k, i, j) = median(voxelValues);
                    voxelValues.clear();
                }
            }
        }
    }
}

void ProgStatisticalMap::computemMADMap()
{ 
    #ifdef DEBUG_STATISTICAL_MAP
    std::cout << "    Calculating MAD map..." << std::endl;
    #endif

    std::vector<double> voxelValues;
    voxelValues.reserve(Ndim);

    // Iterate for every voxel in the volume's shape
    for(size_t k = 0; k < Zdim; k++)
	{
        for(size_t j = 0; j <Xdim; j++)
		{
			for(size_t i = 0; i < Ydim; i++)
            {
                if (DIRECT_ZYX_ELEM(ROI_mask, k, i, j) > 0)
                {
                    for (size_t n = 0; n < Ndim; n++)
                    {
                        voxelValues.push_back(abs(DIRECT_NZYX_ELEM(referenceMapPool(), n, k, i, j) - DIRECT_ZYX_ELEM(medianMap(), k, i, j)));
                    }

                    DIRECT_ZYX_ELEM(MADMap(), k, i, j) = median(voxelValues);
                    voxelValues.clear();
                }                
            }
        }
    }
}


void ProgStatisticalMap::computeStatisticalMaps()
{
    #ifdef DEBUG_STATISTICAL_MAP
    std::cout << "    Computing statisical map..." << std::endl;
    #endif

    // Compute mean and standard deviation maps
    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(avgVolume())
    {
        double sum  = DIRECT_MULTIDIM_ELEM(avgVolume(),n);
        double sum2 = DIRECT_MULTIDIM_ELEM(stdVolume(),n);
        double mean = sum/Ndim;

        DIRECT_MULTIDIM_ELEM(avgVolume(),n) = mean;
        DIRECT_MULTIDIM_ELEM(stdVolume(),n) = sqrt(sum2/Ndim - mean*mean);
    }

    // Update positive mask from average map for posterior analysis (std>1 in protein radius)
    if (proteinMaskProvided) 
    {
        positiveMask = ROI_mask;
    } 
    else 
    {
        
        double avg_av, std_av;
        avgVolume().computeAvgStdev_within_binary_mask(ROI_mask, avg_av, std_av);
        std::cout << "    STd of avgVolume() in ROI_mask mask: " << std_av << std::endl;

        positiveMask.initZeros(Zdim, Ydim, Xdim);

        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(avgVolume())
        {
            // Here we update positive mask on the average map so region definition is more robust
            if (DIRECT_MULTIDIM_ELEM(avgVolume(), n) > signal_std_thr*std_av && DIRECT_MULTIDIM_ELEM(ROI_mask, n) > 0)
            {
                DIRECT_MULTIDIM_ELEM(positiveMask, n) = 1;
            }
        }
    }

    #ifdef DEBUG_OUTPUT_FILES
    Image<int> saveImage;
    std::string debugFileFn = fn_oroot + "positive_mask.mrc";

    saveImage() = positiveMask;
    saveImage.MDMainHeader.setValue(MDL_SAMPLINGRATE_X, sampling_rate);
    saveImage.MDMainHeader.setValue(MDL_SAMPLINGRATE_Y, sampling_rate);
    saveImage.MDMainHeader.setValue(MDL_SAMPLINGRATE_Z, sampling_rate);
    saveImage.write(debugFileFn);

    std::cout << "    Positive mask saved at: " << debugFileFn << std::endl;
    #endif   
}

void ProgStatisticalMap::calculateZscoreMADMap()
{
    #ifdef DEBUG_STATISTICAL_MAP
    std::cout << "    Calculating Zscore MAD map..." << std::endl;
    #endif

    double mapMAD;
    double foo;
    MADMap().computeAvgStdev_within_binary_mask(positiveMask, mapMAD, foo);
    mapMAD = mapMAD * 1.4826; // Scale MAD to estimate sigma under normality

    #ifdef DEBUG_STATISTICAL_MAP
    std::cout << "    Global MAD value: " << mapMAD << std::endl;
    #endif

    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(V())
    {
        if (DIRECT_MULTIDIM_ELEM(ROI_mask,n) > 0)
        {
            double mad_local = DIRECT_MULTIDIM_ELEM(MADMap(), n);
            mad_local = mad_local * 1.4826; // Scale MAD to estimate sigma under normality
            double median_local  = DIRECT_MULTIDIM_ELEM(medianMap(), n);
            double val = DIRECT_MULTIDIM_ELEM(V(), n);

            double zscoreMAD = 0.0;
            double zscore = 0.0;
            
            zscoreMAD = (val - median_local) / sqrt(mapMAD*mapMAD + mad_local * mad_local);
            // zscoreMAD = (DIRECT_MULTIDIM_ELEM(V(),n) - DIRECT_MULTIDIM_ELEM(avgVolume(),n)) / sqrt(mapMAD*mapMAD + mad_local * mad_local);
            zscore  = (DIRECT_MULTIDIM_ELEM(V(),n) - DIRECT_MULTIDIM_ELEM(avgVolume(),n)) / sqrt(mapMAD*mapMAD + DIRECT_MULTIDIM_ELEM(stdVolume(),n)*DIRECT_MULTIDIM_ELEM(stdVolume(),n));
            // zscore  = (DIRECT_MULTIDIM_ELEM(V(),n) - DIRECT_MULTIDIM_ELEM(avgVolume(),n)) / sqrt(mad_local*mad_local + DIRECT_MULTIDIM_ELEM(stdVolume(),n)*DIRECT_MULTIDIM_ELEM(stdVolume(),n));
            // zscore  = (DIRECT_MULTIDIM_ELEM(V(),n) - DIRECT_MULTIDIM_ELEM(avgVolume(),n)) / sqrt(DIRECT_MULTIDIM_ELEM(stdVolume(),n)*DIRECT_MULTIDIM_ELEM(stdVolume(),n));

            DIRECT_MULTIDIM_ELEM(V_ZscoresMAD(), n) = zscoreMAD;
            DIRECT_MULTIDIM_ELEM(V_Zscores(), n) = zscore;
        }
    }

    // Calculate different mask
    #ifdef DEBUG_STATISTICAL_MAP
    std::cout << "    Calculating different mask..." << std::endl;
    #endif

    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(V_Zscores())
    {
        if (DIRECT_MULTIDIM_ELEM(ROI_mask,n) > 0)
        {
            if (DIRECT_MULTIDIM_ELEM(V_Zscores(), n) > significance_thr)
            {
                DIRECT_MULTIDIM_ELEM(differentMask,n) = 1;
            }
        }
    }

    // Apply morphological operations to clean different mask
    // double epsilon = 1e-5;
    // MultidimArray<double> differentMask_double;
    // differentMask_double.initZeros(Zdim, Ydim, Xdim);

    // FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(differentMask)
    // {
    //     DIRECT_MULTIDIM_ELEM(differentMask_double, n) = 1.0 * DIRECT_MULTIDIM_ELEM(differentMask, n);
    // }

    // removeSmallComponents(differentMask_double, 5);

    // MultidimArray<double> differentMask_double_tmp = differentMask_double;
    // int neig = 18;   // Neighbourhood
    // int count = 0;  // Min number of empty elements in neighbourhood
    // int size = 5;   // Number of iterations or erosion 
    //  closing3D(differentMask_double_tmp, differentMask_double, neig, count, size);

    // FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(differentMask_double)
    // {
    //     if (DIRECT_MULTIDIM_ELEM(differentMask_double, n) > epsilon)
    //     {
    //         DIRECT_MULTIDIM_ELEM(differentMask, n) = 1;
    //     }
    //     else
    //     {
    //         DIRECT_MULTIDIM_ELEM(differentMask, n) = 0;
    //     }
    // }

    // Calculate coincident mask
    #ifdef DEBUG_STATISTICAL_MAP
    std::cout << "    Calculating coincident mask..." << std::endl;
    #endif

    // Normalize map on positive densities dividing by std
    double avg_v, std_v;
    V().computeAvgStdev_within_binary_mask(positiveMask, avg_v, std_v);
    (void)avg_v; // keep call/signature, silence unused local
    std::cout << "    std of V() in postive mask: " << std_v << std::endl;

    double avg_av, std_av;
    avgVolume().computeAvgStdev_within_binary_mask(positiveMask, avg_av, std_av);
    (void)avg_av; // keep call/signature, silence unused local
    std::cout << "    std of avgVolume() in postive mask: " << std_av << std::endl;

    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(V())
    {
        if (DIRECT_MULTIDIM_ELEM(positiveMask,n) > 0)
        {
            // Reward signal consistency (over the noise)
            bool consistency = abs(DIRECT_MULTIDIM_ELEM(V_Zscores(), n)) < 1;
            
            // Reward signal intensity
            bool intesity = DIRECT_MULTIDIM_ELEM(V(),n) > signal_std_thr * std_v && DIRECT_MULTIDIM_ELEM(avgVolume(),n) > signal_std_thr * std_av;

            if (intesity && consistency)
                DIRECT_MULTIDIM_ELEM(coincidentMask,n) = 1;
        }
    }

    #ifdef DEBUG_STATISTICAL_MAP
    std::cout << "    Zscore MAD map calculated successfully!" << std::endl;
    #endif
}


void ProgStatisticalMap::weightMap()
{
    #ifdef DEBUG_WEIGHT_MAP
    std::cout << "    Calculating POF (comparing P95 in each region)..." << std::endl;
    #endif

    // ---------------------------
    // Parámetros fijos y estables
    // ---------------------------
    const double Q = 0.95;
    const size_t BOOTSTRAP_ITERS = 1000;
    const size_t N_BOOT_DEFAULT = 2000; 
    const double CI_ALPHA       = 0.05;

    // ------------------------------------------------------------------------------------------------------
    // FOR TESTING) Cargar máscara diferente
    // Image<int> readMask;
    
    // Tripamal
    // readMask.read("/home/fpdeisidro/testBench/publication_FSCoh+StatMaps/Tripamal_PO/fullOccDifferentMask.mrc");
    // readMask.read("/home/fpdeisidro/testBench/publication_FSCoh+StatMaps/Tripamal_PO/StatisticalMaps_TM_localAlignment_BestResultsSoFar/100_postprocess_rescaled_differentMask.mrc");
    // readMask.read("/home/fpdeisidro/testBench/publication_FSCoh+StatMaps/Tripamal_PO_DB/StatisticalMaps_paper/P0_100_differentMask.mrc");
    
    // Betagal
    // readMask.read("/home/fpdeisidro/testBench/publication_FSCoh+StatMaps/Betagal_PO/StatisticalMaps_paper/00100_postprocess_rescaled_ali_differentMask.mrc");

    // differentMask = readMask();
    // ------------------------------------------------------------------------------------------------------

    // 1) Definir región de fondo (como la región dilatada de la máscara diferente)
    double epsilon = 1e-6;
    MultidimArray<double> differentMask_double;
    differentMask_double.initZeros(Zdim, Ydim, Xdim);

    MultidimArray<double> differentMask_dilated_double;
    differentMask_dilated.initZeros(Zdim, Ydim, Xdim);
    differentMask_dilated_double.initZeros(Zdim, Ydim, Xdim);

    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(positiveMask)
    {
        DIRECT_MULTIDIM_ELEM(differentMask_double, n) = 1.0 * DIRECT_MULTIDIM_ELEM(differentMask, n);
    }

    int neig = 18;  // Neighbourhood
    int count = 1;  // Min number of empty elements in neighbourhood
    int size = 1;   // Number of iterations

    // Remove small components to avoid dilating noise
    if (remove_small_components)
    {
        removeSmallComponents(differentMask_double, remove_small_components_size);
    }

    dilate3D(differentMask_double, differentMask_dilated_double, neig, count, size);

    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(differentMask_dilated)
    {
        // Update different mask (after remove small components)
        if (DIRECT_MULTIDIM_ELEM(differentMask_double, n) > epsilon)
        {
            DIRECT_MULTIDIM_ELEM(differentMask, n) = 1;
        }
        else
        {
            DIRECT_MULTIDIM_ELEM(differentMask, n) = 0;
        }

        // Create dilated mask 
        if (DIRECT_MULTIDIM_ELEM(differentMask_dilated_double, n) > epsilon)
        {
            DIRECT_MULTIDIM_ELEM(differentMask_dilated, n) = 1;
        }
    }
    
    // 2) Extraer valores de mapa en cada ROI (igual que antes)
    std::vector<double> valsCoincident, valsDifferent, valsBackground;
    valsCoincident.reserve(4096);
    valsDifferent.reserve(4096);
    valsBackground.reserve(4096);

    // Capture values from coincident, different and background ROIs
    // double epsilon = 1e-5;

    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(V())
    {
        if (DIRECT_MULTIDIM_ELEM(coincidentMask, n) > 0)
            valsCoincident.push_back(DIRECT_MULTIDIM_ELEM(V(), n));
        
        if (DIRECT_MULTIDIM_ELEM(differentMask, n) > 0)
            valsDifferent.push_back(DIRECT_MULTIDIM_ELEM(V(), n));
        
        if ((DIRECT_MULTIDIM_ELEM(differentMask_dilated, n) > epsilon) && !(DIRECT_MULTIDIM_ELEM(differentMask, n) > epsilon) && !(DIRECT_MULTIDIM_ELEM(coincidentMask, n) > epsilon))
            valsBackground.push_back(DIRECT_MULTIDIM_ELEM(V(), n));
    }

    const size_t nC = valsCoincident.size();
    const size_t nD = valsDifferent.size();
    const size_t nB = valsBackground.size();
    
    #ifdef DEBUG_WEIGHT_MAP
    std::cout << "        ROI sizes: coincident=" << nC << ", different=" << nD << ", background=" << nB << std::endl;
    #endif

    if (nC == 0 || nD == 0 || nB == 0) {
        std::cerr << "  [WARN] Empty ROI; skipping correction." << std::endl;
        return;
    }

    // 3) Percentil helper (linear interpolation)
    auto percentile_of = [](const std::vector<double>& v, double q) -> double {
        if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
        std::vector<double> tmp = v;
        std::sort(tmp.begin(), tmp.end());
        const double pos = q * (tmp.size() - 1);
        const size_t idx = static_cast<size_t>(pos);
        const double frac = pos - idx;
        if (idx + 1 < tmp.size())
            return tmp[idx] * (1.0 - frac) + tmp[idx + 1] * frac;
        return tmp[idx];
    };

    // 4) rawPOF (no bootstrap) for reference
    const double S_coinc = percentile_of(valsCoincident, Q);
    const double S_diff  = percentile_of(valsDifferent, Q);
    const double S_background  = percentile_of(valsBackground, Q);
    if (S_coinc <= 0.0) {
        std::cerr << "  [WARN] Reference percentile <= 0; skipping correction." << std::endl;
        return;
    }
    const double rawPOF = (S_diff-S_background) / (S_coinc-S_background);

    #ifdef DEBUG_WEIGHT_MAP
    std::cout << "        p" << int(Q*100) << " coincident --------------------> " << S_coinc << std::endl;
    std::cout << "        p" << int(Q*100) << " different  --------------------> " << S_diff  << std::endl;
    std::cout << "        p" << int(Q*100) << " background --------------------> " << S_background  << std::endl;
    std::cout << "        raw POF (fixed-percentile) --------------> " << rawPOF << std::endl;
    #endif

    // 5) Bootstrap
    const size_t N_BOOT = std::min({N_BOOT_DEFAULT, nC, nD, nB});

    #ifdef DEBUG_WEIGHT_MAP
    std::cout << "        Bootstrap: N=" << N_BOOT << " iters=" << BOOTSTRAP_ITERS << std::endl;
    #endif

    std::mt19937 rng(12345);
    std::uniform_int_distribution<size_t> uniC(0, nC - 1);
    std::uniform_int_distribution<size_t> uniD(0, nD - 1);
    std::uniform_int_distribution<size_t> uniB(0, nB - 1);

    std::vector<double> pofSamples;
    pofSamples.reserve(BOOTSTRAP_ITERS);

    std::vector<double> sampleC; sampleC.reserve(N_BOOT);
    std::vector<double> sampleD; sampleD.reserve(N_BOOT);
    std::vector<double> sampleB; sampleB.reserve(N_BOOT);

    for (size_t k = 0; k < BOOTSTRAP_ITERS; ++k)
    {
        sampleC.clear();
        sampleD.clear();
        sampleB.clear();
        for (size_t i = 0; i < N_BOOT; ++i) {
            sampleC.push_back(valsCoincident[uniC(rng)]);
            sampleD.push_back(valsDifferent[uniD(rng)]);
            sampleB.push_back(valsBackground[uniB(rng)]);
        }
        const double S_coinc_bs      = percentile_of(sampleC, Q);
        const double S_diff_bs       = percentile_of(sampleD, Q);
        const double S_background_bs = percentile_of(sampleB, Q);
        
        if (S_background_bs > S_coinc_bs || S_background > S_diff_bs)
        {
            pofSamples.push_back(S_diff_bs / S_coinc_bs);
        }
        else
        {
            pofSamples.push_back((S_diff_bs - S_background_bs) / (S_coinc_bs - S_background_bs));
        }
    }

    if (pofSamples.empty()) {
        std::cerr << "    [WARN] Bootstrap failed; skipping correction." << std::endl;
        return;
    }

    std::sort(pofSamples.begin(), pofSamples.end());
    auto p_boot = [&](double q)->double {
        const double pos = q * (pofSamples.size() - 1);
        const size_t idx = static_cast<size_t>(pos);
        const double frac = pos - idx;
        if (idx + 1 < pofSamples.size())
            return pofSamples[idx] * (1.0 - frac) + pofSamples[idx + 1] * frac;
        return pofSamples[idx];
    };

    const double pofMedian = p_boot(0.50);
    const double pofLo     = p_boot(CI_ALPHA / 2.0);
    const double pofHi     = p_boot(1.0 - CI_ALPHA / 2.0);
    const double pofMin    = p_boot(0);
    const double pofMax    = p_boot(1.0);

    #ifdef DEBUG_WEIGHT_MAP
    std::cout << "        Bootstrap POF median --------------------> " << pofMedian << std::endl;
    std::cout << "        Bootstrap POF absolute interval [" << pofMin << ", " << pofMax << "]" << std::endl;
    std::cout << "        Bootstrap POF confidence interval [" << pofLo << ", " << pofHi << "]" << std::endl;
    #endif

    // 6) Decisión final (idéntica)
    double finalPOF = 1.0;
    if (pofMedian < 1.0) {
        finalPOF = pofMedian;
    }

    #ifdef VERBOSE_OUTPUT
    std::cout << "    Calculated Partial Occupancy Factor (POF) " << finalPOF << std::endl;
    #endif

    // ---------------------------------------------------------------------
    // 7) Apply correction
    // ---------------------------------------------------------------------
    if (finalPOF < 1.0)
    {
        double correctionFactor = 1 - finalPOF;

        #ifdef VERBOSE_OUTPUT
        std::cout << "    Applying correction with factor: " << correctionFactor << std::endl;
        #endif

        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(V())
        {
            DIRECT_MULTIDIM_ELEM(V(), n) = DIRECT_MULTIDIM_ELEM(V(), n) - DIRECT_MULTIDIM_ELEM(avgVolume(), n) * correctionFactor ;
        }
    }
    else
    {
        #ifdef VERBOSE_OUTPUT
        std::cout << "    No significant difference detected; skipping correction." << std::endl;
        #endif
    }

    // Store the final POF into the object
    partialOccupancyFactor = finalPOF;
}


// Utils methods ===================================================================
void ProgStatisticalMap::generateSideInfo()
{
    Xdim = XSIZE(V());
    Ydim = YSIZE(V());
    Zdim = ZSIZE(V());

    fn_out_avg_map = fn_oroot + "statsMap_avg.mrc";
    fn_out_std_map = fn_oroot + "statsMap_std.mrc";
    fn_out_median_map = fn_oroot + "statsMap_median.mrc";
    fn_out_mad_map = fn_oroot + "statsMap_mad.mrc";

    createRadiusMask();
}

void ProgStatisticalMap::createRadiusMask()
{
    ROI_mask.initZeros(Zdim, Ydim, Xdim);

    if (proteinMaskProvided)
    {
        Image<int> maskImage;
        maskImage.read(fn_mask);
        ROI_mask = maskImage();
    }
    else
    {
        if (protein_radius > 0) // If mas radius is provided
        {
            double radiusInPx = protein_radius / sampling_rate;

            // Directional radius along each direction
            double half_Xdim = (Xdim * 1.0) / 2;
            double half_Ydim = (Ydim * 1.0) / 2;
            double half_Zdim = (Zdim * 1.0) / 2;
            double uz;
            double uy;
            double ux;
            double uz2;
            double uz2y2;
            long n=0;

            for(size_t k=0; k<Zdim; ++k)
            {
                uz = k - half_Zdim;
                uz2 = uz*uz;
                
                for(size_t i=0; i<Ydim; ++i)
                {
                    uy = i - half_Ydim;
                    uz2y2 = uz2 + uy*uy;

                    for(size_t j=0; j<Xdim; ++j)
                    {
                        ux = j - half_Xdim;
                        ux = sqrt(uz2y2 + ux*ux);

                        if (ux < radiusInPx)
                        {
                            DIRECT_MULTIDIM_ELEM(ROI_mask,n) = 1;
                        }

                        ++n;
                    }
                }
            }
        }
        else // If no mask radius is provided, use full map
        {
            ROI_mask.initConstant(1);
        }
    }

    #ifdef DEBUG_OUTPUT_FILES
    Image<int> saveImage;
    std::string debugFileFn = fn_oroot + "ROI_mask.mrc";

    saveImage() = ROI_mask;
    saveImage.MDMainHeader.setValue(MDL_SAMPLINGRATE_X, sampling_rate);
    saveImage.MDMainHeader.setValue(MDL_SAMPLINGRATE_Y, sampling_rate);
    saveImage.MDMainHeader.setValue(MDL_SAMPLINGRATE_Z, sampling_rate);
    saveImage.write(debugFileFn);

    std::cout << "    ROI mask saved at: " << debugFileFn << std::endl;
    #endif   
} 


double ProgStatisticalMap::median(std::vector<double> v) 
{
    if (v.empty()) {
        throw std::invalid_argument("Cannot compute median of an empty vector");
    }

    std::sort(v.begin(), v.end());
    size_t n = v.size();

    if (n % 2 == 1) {
        // Odd number of elements
        return static_cast<double>(v[n / 2]);
    } else {
        // Even number of elements
        return (static_cast<double>(v[n / 2 - 1]) + static_cast<double>(v[n / 2])) / 2.0;
    }
}
